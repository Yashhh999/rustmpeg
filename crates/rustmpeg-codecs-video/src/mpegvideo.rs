//! `libavcodec/mpegvideo.c` (FFmpeg release/9.1) — literal port of the
//! generic DCT-based hybrid video codec context.
//!
//! # Provenance
//!
//! Ported verbatim from FFmpeg release/9.1:
//! * `libavcodec/mpegvideo.c` — every function in the file
//!   (`gray16`, `gray8`, `dsp_init`, `ff_mpv_idct_init`,
//!   `ff_mpv_init_duplicate_contexts`, `free_duplicate_context`,
//!   `free_duplicate_contexts`, `ff_update_duplicate_context`,
//!   `ff_mpv_common_defaults`, `free_buffer_pools`,
//!   `ff_mpv_init_context_frame`, `ff_mpv_common_init`,
//!   `ff_mpv_free_context_frame`, `ff_mpv_common_end`,
//!   `ff_clean_intra_table_entries`, `ff_init_block_index`,
//!   `ff_set_qscale`).
//! * `libavcodec/mpegvideo.h` — `MpegEncContext`, `ScanTable`,
//!   `OutputFormat`, `MAX_THREADS` and the `MV_*` / `MSMP4_*` /
//!   `CHROMA_*` constants.
//! * `libavcodec/mpegpicture.h` — `ScratchpadContext`,
//!   `BufferPoolContext`, `MPVPicture`, `MPVWorkPicture`,
//!   `MPV_MAX_PLANES`, `EDGE_WIDTH`.
//! * `libavcodec/error_resilience.h` — `ERContext`, `ERPicture`.
//!
//! The following cross-file dependencies are ported locally (their own
//! modules are ported by other agents; the local copies keep this module
//! self-contained and are marked with the upstream file they mirror):
//! * `ff_init_scantable` — `libavcodec/mpegvideo_unquantize.c`.
//! * `ff_mpv_framesize_alloc`, `ff_mpv_unref_picture` —
//!   `libavcodec/mpegpicture.c`.
//! * `ff_mpeg_er_init` — `libavcodec/mpeg_er.c`.
//! * `ff_er_init` — `libavcodec/error_resilience.c` (the `sad` callback is
//!   `pix_abs16_c` from `libavcodec/me_cmp.c`).
//! * `av_pix_fmt_get_chroma_sub_sample` — `libavutil/pixdesc.c`.
//! * `av_image_check_size` — `libavutil/imgutils.c` (delegates to the
//!   crate's `av_image_check_size2`).
//!
//! # Rust mapping of the C struct
//!
//! * `struct AVCodecContext *avctx` → [`AvctxHandle`], a shared
//!   `Rc<RefCell<AVCodecContext>>` (C's mutable pointer). The crate's
//!   `AVCodecContext` keeps option-addressed fields behind `AVOption`
//!   accessors (`pix_fmt()`, `flags()`, `option_int("debug")`, ...), which
//!   the port uses exactly where C reads the struct fields.
//! * Raw pointers into owned allocations (`dc_val`, `ac_val`, `coded_block`,
//!   `p_field_mv_table[i][j]`, `dest[3]`, `er.dc_val[3]`, ...) → element or
//!   byte offsets into the corresponding `Vec` / plane buffer. `dest` is
//!   `isize` because `ff_init_block_index` legitimately computes
//!   `data + (mb_x - 1) * 16` (negative for `mb_x == 0`; the picture
//!   borders make it valid in C).
//! * Owned byte/element buffers (`dc_val_base`, `ac_val_base`,
//!   `mb_index2xy`, `mbskip_table`, ...) → `Vec<T>`.
//! * `memcpy(dst, src, sizeof(MpegEncContext))` / `av_memdup` →
//!   [`MpegEncContext`]: `Clone`. **Deviation:** C's copy is a shallow
//!   bitwise copy (all buffer pointers are shared); the Rust `Clone`
//!   deep-copies the `Vec` buffers. Single-context use (the only mode this
//!   crate exercises — there is no slice-threading framework) is
//!   unaffected; the per-slice buffer sharing of the C slice path is not
//!   modelled.
//! * `thread_context[0] = s` (C self-pointer) → `None`: safe Rust cannot
//!   self-reference from `&mut MpegEncContext`. Upstream only ever *writes*
//!   `thread_context[0]` (mpegvideo.c / mpegvideo_dec.c), never reads it.
//! * `union { thread_context, mpeg12_contexts, enc_contexts }` → the
//!   `thread_context` member only; the other two union aliases are not
//!   modelled.
//! * `AVRefStructPool *` pools → `Option<Rc<AVRefStructPool<Vec<u8>>>>`
//!   (see [`alloc_byte_pool`]).
//! * `atomic_int error_count` → `i32` (single-threaded port).
//! * `void (*dct_unquantize_*)(...)`, `er.sad`, `er.decode_mb` →
//!   `Option<fn(...)>`; `er.opaque` (C self-pointer) → `None`.
//!
//! # Documented limits
//!
//! * **No slice threading.** `avctx->active_thread_type` is always 0 (the
//!   crate has no slice-threading framework), so `nb_slices` is 1 unless
//!   `encoding && avctx->slices`. The `active_thread_type & FF_THREAD_SLICE`
//!   branch of `ff_mpv_init_context_frame` is therefore dead code.
//! * **OOM.** `av_mallocz`/`av_calloc` failures are modelled where the
//!   crate's allocator exposes them (`av_mallocz`, refstruct pools);
//!   plain `vec![]` allocations abort on OOM exactly like Rust's
//!   allocator (the C `AVERROR(ENOMEM)` paths for those are not
//!   observable).
//! * **`avctx->hwaccel`** is not modelled by the crate's `AVCodecContext`
//!   (always absent), so the hardware early-return in
//!   `ff_mpv_framesize_alloc` is dead code.
//! * **`ff_clean_intra_table_entries`** with a NULL `ac_val` is UB in C
//!   (callers guarantee `out_format == FMT_H263`); the Rust port skips the
//!   AC part when `ac_val_base` is empty instead of panicking.
//! * **Negative strides.** C supports negative `linesize` (bottom-up
//!   pictures); the safe-Rust slice model cannot address memory before a
//!   buffer start, so `gray16`/`gray8` assert on negative row offsets
//!   (same convention as the crate's other DSP kernels).
//! * `er.decode_mb` / `er.opaque`: C wires `mpeg_er_decode_mb` (which calls
//!   `ff_mpv_reconstruct_mb`, ported in `mpegvideo_dec.c`). This module
//!   leaves them `None`; `error_resilience.c` is ported separately.
//!
//! # Traps
//!
//! * `ff_mpv_init_context_frame` allocates `p_field_mv_table_base` with
//!   `av_calloc(mv_table_size, 4 * sizeof(*tmp))` = `4 * mv_table_size`
//!   `[i16; 2]` elements, but then skips `mb_stride + 1` elements before
//!   placing four tables of `mv_table_size` each — the last table runs
//!   `mb_stride + 1` elements past the allocation (a long-standing
//!   upstream quirk). The port reproduces the exact allocation size and
//!   offsets; any out-of-bounds *use* is caught by Rust bounds checks
//!   instead of being silent heap corruption.
//! * `ff_init_block_index` computes `dest[i] = data[i] + (mb_x - 1U) <<
//!   width_of_mb` in *unsigned* arithmetic: for `mb_x == 0` the offset is
//!   negative (`-16` luma, `-8` chroma at 8-bit). The port reproduces the
//!   wrap with `u32::wrapping_sub` + `wrapping_shl` and stores `isize`.
//! * `ff_clean_intra_table_entries` writes two `i16` per 32-bit store
//!   (`AV_WN32A`/`AV_WN32` of `1024 << 16 | 1024`): `dc_val[xy]`,
//!   `dc_val[xy + 1]`, `dc_val[xy + wrap]`, `dc_val[xy + wrap + 1]`.
//! * `ff_mpv_idct_init` only *sets* `idsp.mpeg4_studio_profile` for
//!   `AV_CODEC_ID_MPEG4` and never clears it (sticky across calls).
//! * `ff_set_qscale` clamps to `[1, 31]` *before* the table lookups;
//!   `chroma_qscale_table` is the identity by default
//!   (`ff_mpv_common_defaults`), `y_dc_scale_table` / `c_dc_scale_table`
//!   are codec-supplied (empty → panic, like C's NULL deref).
//! * `ff_mpv_init_duplicate_contexts` rounds slice boundaries with
//!   `nb_slices / 2` (integer division) — e.g. `mb_height = 3,
//!   nb_slices = 2` → `(0, 2), (2, 3)`.
//! * `ff_mpv_framesize_alloc` returns `AVERROR_PATCHWELCOME` (a *tag*
//!   error, `-0x45574150`) for `linesizeabs < 24`, not `ENOMEM`.
//! * `gray16`/`gray8` fill rows `h-1 .. 0` (the C `while (h--)` decrements
//!   first).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::bool_to_int_with_if,
    clippy::single_match,
    clippy::single_match_else,
    clippy::manual_clamp,
    clippy::doc_markdown,
    clippy::missing_errors_doc
)]

use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, av_image_check_size2, AVCodecContext, AV_CODEC_EXPORT_DATA_MVS,
    AV_CODEC_FLAG_INTERLACED_ME, FF_DEBUG_NOMC,
};
use rustmpeg_codec_core::blockdsp::{ff_blockdsp_init, BlockDSPContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4};
use rustmpeg_codec_core::h264chroma::H264ChromaContext;
use rustmpeg_codec_core::hpeldsp::{ff_hpeldsp_init, HpelDSPContext};
use rustmpeg_codec_core::idctdsp::{ff_idctdsp_init, IDCTDSPContext};
use rustmpeg_codec_core::mpegutils::{PICT_BOTTOM_FIELD, PICT_FRAME};
use rustmpeg_codec_core::qpeldsp::QpelDSPContext;
use rustmpeg_codec_core::videodsp::{ff_videodsp_init, VideoDSPContext};
use rustmpeg_util::mem::av_mallocz;
use rustmpeg_util::refstruct::{
    av_refstruct_pool_alloc_ext, AVRefStruct, AVRefStructInit, AVRefStructPool,
    AVRefStructReset,
};
use rustmpeg_util::{
    averror, av_log, AVBuffer, AVFrame, AV_LOG_ERROR, AV_LOG_WARNING, AV_PIX_FMT_NONE,
    AVERROR_PATCHWELCOME,
};
use std::cell::RefCell;
use std::rc::Rc;

use crate::h263_tables::{ALTERNATE_VERTICAL_SCAN, DEFAULT_CHROMA_QSCALE_TABLE};
use crate::mathtables::FF_ZIGZAG_DIRECT;

// ============================================================================
// libavcodec/mpegvideo.h / mpegutils.h / mpegpicture.h constants
// ============================================================================

/// `MAX_THREADS` (mpegvideo.h).
pub const MAX_THREADS: usize = 32;

/// `MPV_MAX_PLANES` (mpegpicture.h).
pub const MPV_MAX_PLANES: usize = 3;

/// `EDGE_WIDTH` (mpegpicture.h).
pub const EDGE_WIDTH: i32 = 16;

/// `MSMP4_UNUSED` (mpegvideo.h `msmpeg4_version` enum).
pub const MSMP4_UNUSED: i32 = 0;
/// `MSMP4_V1`.
pub const MSMP4_V1: i32 = 1;
/// `MSMP4_V2`.
pub const MSMP4_V2: i32 = 2;
/// `MSMP4_V3`.
pub const MSMP4_V3: i32 = 3;
/// `MSMP4_WMV1`.
pub const MSMP4_WMV1: i32 = 4;
/// `MSMP4_WMV2`.
pub const MSMP4_WMV2: i32 = 5;
/// `MSMP4_VC1` (VC-1 image, WMV3 image, MSS2).
pub const MSMP4_VC1: i32 = 6;

/// `MV_DIR_FORWARD` (mpegvideo.h).
pub const MV_DIR_FORWARD: i32 = 1;
/// `MV_DIR_BACKWARD`.
pub const MV_DIR_BACKWARD: i32 = 2;
/// `MV_DIRECT`.
pub const MV_DIRECT: i32 = 4;

/// `MV_TYPE_16X16` (mpegvideo.h).
pub const MV_TYPE_16X16: i32 = 0;
/// `MV_TYPE_8X8`.
pub const MV_TYPE_8X8: i32 = 1;
/// `MV_TYPE_16X8`.
pub const MV_TYPE_16X8: i32 = 2;
/// `MV_TYPE_FIELD`.
pub const MV_TYPE_FIELD: i32 = 3;
/// `MV_TYPE_DMV`.
pub const MV_TYPE_DMV: i32 = 4;

/// `CHROMA_420` (mpegvideo.h).
pub const CHROMA_420: i32 = 1;
/// `CHROMA_422`.
pub const CHROMA_422: i32 = 2;
/// `CHROMA_444`.
pub const CHROMA_444: i32 = 3;

// POSIX errnos used by the AVERROR() returns (libavutil/error.h).
const EINVAL: i32 = 22;
const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;

/// `FFALIGN(x, a)` (libavutil/common.h).
#[inline]
fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

// ============================================================================
// libavcodec/mpegvideo.h — ScanTable / OutputFormat
// ============================================================================

/// `ScanTable` (mpegvideo.h).
///
/// `scantable` is the *source* scan table pointer (C `const uint8_t *`);
/// the port requires it to be `'static` (upstream callers always pass the
/// file-scope tables `ff_zigzag_direct` / `ff_alternate_vertical_scan` /
/// `ff_wmv1_scantable`).
#[derive(Clone, Copy)]
pub struct ScanTable {
    /// `const uint8_t *scantable`.
    pub scantable: Option<&'static [u8; 64]>,
    /// `uint8_t permutated[64]`.
    pub permutated: [u8; 64],
    /// `uint8_t raster_end[64]`.
    pub raster_end: [u8; 64],
}

impl Default for ScanTable {
    fn default() -> Self {
        // `[u8; 64]: Default` is not implemented by std (arrays > 32).
        Self {
            scantable: None,
            permutated: [0; 64],
            raster_end: [0; 64],
        }
    }
}

/// `enum OutputFormat` (mpegvideo.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum OutputFormat {
    /// `FMT_MPEG1`.
    #[default]
    FmtMpeg1 = 0,
    /// `FMT_H261`.
    FmtH261 = 1,
    /// `FMT_H263`.
    FmtH263 = 2,
    /// `FMT_MJPEG`.
    FmtMjpeg = 3,
    /// `FMT_SPEEDHQ`.
    FmtSpeedhq = 4,
}

// ============================================================================
// libavutil/pixdesc.c / imgutils.c — local dependency ports
// ============================================================================

/// `av_pix_fmt_get_chroma_sub_sample()` (libavutil/pixdesc.c):
/// returns `(log2_chroma_w, log2_chroma_h)` or `None` when the pixel format
/// descriptor is unknown (C returns `AVERROR(ENOSYS)`).
fn av_pix_fmt_get_chroma_sub_sample(pix_fmt: i32) -> Option<(i32, i32)> {
    let desc = rustmpeg_util::av_pix_fmt_desc_get(pix_fmt)?;
    Some((desc.log2_chroma_w, desc.log2_chroma_h))
}

/// `av_image_check_size()` (libavutil/imgutils.c):
/// `av_image_check_size2(w, h, INT64_MAX, AV_PIX_FMT_NONE, ...)`.
fn av_image_check_size(w: u32, h: u32) -> i32 {
    av_image_check_size2(w, h, i64::MAX, AV_PIX_FMT_NONE)
}

// ============================================================================
// libavcodec/mpegpicture.h — ScratchpadContext / BufferPoolContext /
// MPVPicture / MPVWorkPicture
// ============================================================================

/// `ScratchpadContext` (mpegpicture.h).
///
/// `obmc_scratchpad` is a byte offset into `scratchpad_buf` (C:
/// `uint8_t *obmc_scratchpad = scratchpad_buf + 16`); `None` models C's
/// NULL.
#[derive(Clone, Debug, Default)]
pub struct ScratchpadContext {
    /// `uint8_t *edge_emu_buffer`.
    pub edge_emu_buffer: Option<Vec<u8>>,
    /// `uint8_t *obmc_scratchpad` (offset into `scratchpad_buf`).
    pub obmc_scratchpad: Option<usize>,
    /// union { `uint8_t *scratchpad_buf`; `uint8_t *rd_scratchpad`; }
    pub scratchpad_buf: Option<Vec<u8>>,
    /// `int linesize`.
    pub linesize: i32,
}

/// `BufferPoolContext` (mpegpicture.h).
///
/// The C pools are `AVRefStructPool *` of runtime-sized byte blocks; the
/// crate's pool is generic over the element type, so each pool is an
/// `AVRefStructPool<Vec<u8>>` wrapped in `Rc` (C's `memcpy` shares the
/// pool handle; `Rc` shares it here). See [`alloc_byte_pool`].
#[derive(Clone, Default)]
pub struct BufferPoolContext {
    /// `struct AVRefStructPool *mbskip_table_pool`.
    pub mbskip_table_pool: Option<Rc<AVRefStructPool<Vec<u8>>>>,
    /// `struct AVRefStructPool *qscale_table_pool`.
    pub qscale_table_pool: Option<Rc<AVRefStructPool<Vec<u8>>>>,
    /// `struct AVRefStructPool *mb_type_pool`.
    pub mb_type_pool: Option<Rc<AVRefStructPool<Vec<u8>>>>,
    /// `struct AVRefStructPool *motion_val_pool`.
    pub motion_val_pool: Option<Rc<AVRefStructPool<Vec<u8>>>>,
    /// `struct AVRefStructPool *ref_index_pool`.
    pub ref_index_pool: Option<Rc<AVRefStructPool<Vec<u8>>>>,
    /// `int alloc_mb_width`.
    pub alloc_mb_width: i32,
    /// `int alloc_mb_height`.
    pub alloc_mb_height: i32,
    /// `int alloc_mb_stride`.
    pub alloc_mb_stride: i32,
}

/// `av_refstruct_pool_alloc(size, flags)` for runtime-sized byte blocks.
///
/// The crate's [`AVRefStructPool`] is generic over the element type, so a
/// pool of `block_size`-byte blocks is modelled as
/// `AVRefStructPool<Vec<u8>>`: `init_cb` sizes (and zeroes) fresh entries,
/// and — when C passes `AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME` — `reset_cb`
/// re-zeroes every returned entry. C zeroes on every `get`; zeroing on
/// return is observably identical (fresh entries are zeroed by `init_cb`
/// in both models). The C `flags` argument is therefore *not* forwarded to
/// the crate's pool (forwarding `ZERO_EVERY_TIME` would reset entries to
/// `Vec::default()` — an empty vector — instead of a zeroed block).
fn alloc_byte_pool(
    block_size: usize,
    zero_every_time: bool,
) -> Option<Rc<AVRefStructPool<Vec<u8>>>> {
    let init_cb: AVRefStructInit<Vec<u8>> = Box::new(move |_opaque, v: &mut Vec<u8>| {
        v.clear();
        v.resize(block_size, 0);
        0
    });
    let reset_cb: Option<AVRefStructReset<Vec<u8>>> = if zero_every_time {
        let bs = block_size;
        Some(Box::new(move |_opaque, v: &mut Vec<u8>| {
            v.clear();
            v.resize(bs, 0);
        }))
    } else {
        None
    };
    av_refstruct_pool_alloc_ext(0, None, Some(init_cb), reset_cb, None, None).map(Rc::new)
}

/// `MPVPicture` (mpegpicture.h).
///
/// The table blocks are pool-allocated refstructs (C `AVRefStruct`
/// references); the `*_table` fields are element/byte offsets into the
/// corresponding `*_base` block (C non-owning pointers).
#[derive(Clone, Default)]
pub struct MPVPicture {
    /// `struct AVFrame *f`.
    pub f: AVFrame,
    /// `int8_t *qscale_table_base`.
    pub qscale_table_base: Option<AVRefStruct<Vec<u8>>>,
    /// `int8_t *qscale_table` (offset into `qscale_table_base`).
    pub qscale_table: usize,
    /// `int16_t (*motion_val_base[2])[2]`.
    pub motion_val_base: [Option<AVRefStruct<Vec<u8>>>; 2],
    /// `int16_t (*motion_val[2])[2]` (offsets into `motion_val_base`).
    pub motion_val: [usize; 2],
    /// `uint32_t *mb_type_base`.
    pub mb_type_base: Option<AVRefStruct<Vec<u8>>>,
    /// `uint32_t *mb_type` (offset into `mb_type_base`).
    pub mb_type: usize,
    /// `uint8_t *mbskip_table`.
    pub mbskip_table: Option<AVRefStruct<Vec<u8>>>,
    /// `int8_t *ref_index[2]`.
    pub ref_index: [Option<AVRefStruct<Vec<u8>>>; 2],
    /// `void *hwaccel_picture_private` (opaque byte block).
    pub hwaccel_picture_private: Option<AVRefStruct<Vec<u8>>>,
    /// `int mb_width`.
    pub mb_width: i32,
    /// `int mb_height`.
    pub mb_height: i32,
    /// `int mb_stride`.
    pub mb_stride: i32,
    /// `int dummy`.
    pub dummy: i32,
    /// `int field_picture`.
    pub field_picture: i32,
    /// `int b_frame_score`.
    pub b_frame_score: i32,
    /// `int reference`.
    pub reference: i32,
    /// `int shared`.
    pub shared: i32,
    /// `int display_picture_number`.
    pub display_picture_number: i32,
    /// `int coded_picture_number`.
    pub coded_picture_number: i32,
}

/// `MPVWorkPicture` (mpegpicture.h) — the work-picture view used by
/// `MpegEncContext.{cur,last,next}_pic`.
///
/// `data[i]` + `data_offset[i]` mirror the crate's `AVFrame` plane model
/// (C `uint8_t *data[3]` points at the plane origin). The table fields are
/// offsets into the blocks owned by `ptr` (C non-owning pointers; `0`
/// models NULL, matching the zeroed C struct).
#[derive(Clone, Default)]
pub struct MPVWorkPicture {
    /// `uint8_t *data[MPV_MAX_PLANES]`.
    pub data: [Option<AVBuffer>; MPV_MAX_PLANES],
    /// Plane origin offset inside `data[i]`'s buffer.
    pub data_offset: [usize; MPV_MAX_PLANES],
    /// `ptrdiff_t linesize[MPV_MAX_PLANES]`.
    pub linesize: [isize; MPV_MAX_PLANES],
    /// `MPVPicture *ptr` (RefStruct reference).
    pub ptr: Option<AVRefStruct<MPVPicture>>,
    /// `int8_t *qscale_table` (offset into `ptr`'s block).
    pub qscale_table: usize,
    /// `int16_t (*motion_val[2])[2]` (offsets).
    pub motion_val: [usize; 2],
    /// `uint32_t *mb_type` (offset).
    pub mb_type: usize,
    /// `uint8_t *mbskip_table` (offset).
    pub mbskip_table: usize,
    /// `int8_t *ref_index[2]` (offsets).
    pub ref_index: [usize; 2],
    /// `int reference`.
    pub reference: i32,
}

// ============================================================================
// libavcodec/error_resilience.h — ERPicture / ERContext
// ============================================================================

/// `ERPicture` (error_resilience.h).
///
/// `tf` / `progress` (threading) are not modelled. `motion_val` /
/// `ref_index` / `mb_type` are offsets into the owning `MPVPicture`'s
/// blocks (C pointers).
#[derive(Clone, Debug, Default)]
pub struct ERPicture {
    /// `AVFrame *f`.
    pub f: AVFrame,
    /// `const struct ThreadFrame *tf` (not modelled).
    pub tf: Option<()>,
    /// `const struct ThreadProgress *progress` (not modelled).
    pub progress: Option<()>,
    /// `int16_t (*motion_val[2])[2]` (offsets).
    pub motion_val: [usize; 2],
    /// `int8_t *ref_index[2]` (offsets).
    pub ref_index: [usize; 2],
    /// `uint32_t *mb_type` (offset).
    pub mb_type: usize,
    /// `int field_picture`.
    pub field_picture: i32,
}

/// `int16_t *dc_val[3]` (error_resilience.h): three pointers into one
/// `s->dc_val` allocation. The Rust port keeps the element offsets (exactly
/// the C pointer arithmetic performed by `ff_mpeg_er_init`); the base
/// allocation is the owning `MpegEncContext::dc_val_base`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DcVal {
    /// Element offsets into `MpegEncContext::dc_val_base`.
    pub off: [usize; 3],
}

/// `int (*sad)(MPVEncContext *unused, const uint8_t *blk1,
/// const uint8_t *blk2, ptrdiff_t stride, int h)` (error_resilience.h).
/// The unused first argument is dropped.
pub type SadFn = fn(&[u8], &[u8], isize, i32) -> i32;

/// `void (*decode_mb)(void *opaque, int ref, int mv_dir, int mv_type,
/// int (*mv)[2][4][2], int mb_x, int mb_y, int mb_intra, int mb_skipped)`
/// (error_resilience.h). C's `opaque` is the `MpegEncContext`; the Rust
/// callback takes it directly.
pub type DecodeMbFn = fn(
    &mut MpegEncContext,
    i32,
    i32,
    i32,
    &[[[i32; 2]; 4]; 2],
    i32,
    i32,
    i32,
    i32,
);

/// `ERContext` (error_resilience.h).
#[derive(Clone, Default)]
pub struct ERContext {
    /// `AVCodecContext *avctx`.
    pub avctx: AvctxHandle,
    /// `int (*sad)(...)`.
    pub sad: Option<SadFn>,
    /// `int *mb_index2xy`.
    pub mb_index2xy: Vec<i32>,
    /// `int mb_num`.
    pub mb_num: i32,
    /// `int mb_width`.
    pub mb_width: i32,
    /// `int mb_height`.
    pub mb_height: i32,
    /// `ptrdiff_t mb_stride`.
    pub mb_stride: isize,
    /// `ptrdiff_t b8_stride`.
    pub b8_stride: isize,
    /// `atomic_int error_count` (C atomic; single-threaded port).
    pub error_count: i32,
    /// `int error_occurred`.
    pub error_occurred: i32,
    /// `uint8_t *error_status_table`.
    pub error_status_table: Vec<u8>,
    /// `uint8_t *er_temp_buffer`.
    pub er_temp_buffer: Vec<u8>,
    /// `int16_t *dc_val[3]` (offsets into the owner's `dc_val_base`).
    pub dc_val: DcVal,
    /// `uint8_t *mbskip_table`.
    pub mbskip_table: Vec<u8>,
    /// `uint8_t *mbintra_table`.
    pub mbintra_table: Vec<u8>,
    /// `int mv[2][4][2]`.
    pub mv: [[[i32; 2]; 4]; 2],
    /// `ERPicture cur_pic`.
    pub cur_pic: ERPicture,
    /// `ERPicture last_pic`.
    pub last_pic: ERPicture,
    /// `ERPicture next_pic`.
    pub next_pic: ERPicture,
    /// `int8_t *ref_index[2]`.
    pub ref_index: [Vec<i8>; 2],
    /// `int16_t (*motion_val_base[2])[2]`.
    pub motion_val_base: [Vec<[i16; 2]>; 2],
    /// `uint16_t pp_time`.
    pub pp_time: u16,
    /// `uint16_t pb_time`.
    pub pb_time: u16,
    /// `int quarter_sample`.
    pub quarter_sample: i32,
    /// `int partitioned_frame`.
    pub partitioned_frame: i32,
    /// `void (*decode_mb)(...)` (C wires `mpeg_er_decode_mb`; not modelled
    /// here — `error_resilience.c` is ported separately).
    pub decode_mb: Option<DecodeMbFn>,
    /// `void *opaque` (C self-pointer to the `MpegEncContext`; `None` —
    /// safe Rust cannot self-reference from `&mut MpegEncContext`).
    pub opaque: Option<Rc<RefCell<MpegEncContext>>>,
}

// ============================================================================
// libavcodec/mpegvideo.h — MpegEncContext
// ============================================================================

/// `void (*dct_unquantize_intra)(const MPVContext *s, int16_t *block,
/// int n, int qscale)` (mpegvideo.h). The block is 64 coefficients.
pub type DctUnquantizeFn = fn(&MpegEncContext, &mut [i16], i32, i32);

/// Shared handle to the codec context (C `struct AVCodecContext *avctx`).
///
/// A newtype over `Rc<RefCell<AVCodecContext>>` so that
/// `MpegEncContext` can derive `Clone`/`Default` while preserving C's
/// shared-mutable-pointer semantics. `Deref`/`DerefMut` expose the
/// `RefCell` (`s.avctx.borrow()`, `s.avctx.borrow_mut()`).
#[derive(Clone)]
pub struct AvctxHandle(Rc<RefCell<AVCodecContext>>);

impl Default for AvctxHandle {
    fn default() -> Self {
        Self(Rc::new(RefCell::new(avcodec_alloc_context3(None))))
    }
}

impl std::ops::Deref for AvctxHandle {
    type Target = RefCell<AVCodecContext>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// NB: no `DerefMut` — `Rc<RefCell<T>>` cannot hand out `&mut RefCell<T>`, and
// `RefCell::borrow_mut()` only needs `&self`, so `Deref` suffices for every
// access pattern (`s.avctx.borrow()`, `s.avctx.borrow_mut()`).

/// `MpegEncContext` (mpegvideo.h) — the generic DCT-based hybrid video
/// codec context. Field order and names mirror the C struct; see the
/// module docs for the pointer → offset mapping.
#[derive(Clone)]
pub struct MpegEncContext {
    // C: AVClass *class;  (not modelled — the crate's AVCodecContext owns
    // the option class)
    /// `int y_dc_scale, c_dc_scale`.
    pub y_dc_scale: i32,
    pub c_dc_scale: i32,
    /// `int ac_pred`.
    pub ac_pred: i32,
    /// `int block_last_index[12]`.
    pub block_last_index: [i32; 12],
    /// `int h263_aic`.
    pub h263_aic: i32,

    /* scantables */
    /// `ScanTable inter_scantable`.
    pub inter_scantable: ScanTable,
    /// `ScanTable intra_scantable`.
    pub intra_scantable: ScanTable,

    /// `struct AVCodecContext *avctx`.
    pub avctx: AvctxHandle,
    /// `int width, height` (picture size, multiple of 16).
    pub width: i32,
    pub height: i32,
    /// `enum OutputFormat out_format`.
    pub out_format: OutputFormat,
    /// `int h263_pred`.
    pub h263_pred: i32,

    /// `enum AVCodecID codec_id`.
    pub codec_id: i32,
    /// `int encoding`.
    pub encoding: i32,
    /// `int workaround_bugs`.
    pub workaround_bugs: i32,
    /// `int codec_tag`.
    pub codec_tag: u32,

    /* the following fields are managed internally by the encoder */

    /* sequence parameters */
    /// `int context_initialized`.
    pub context_initialized: i32,
    /// `int mb_width, mb_height`.
    pub mb_width: i32,
    pub mb_height: i32,
    /// `int mb_stride` (mb_width + 1).
    pub mb_stride: i32,
    /// `int b8_stride` (2 * mb_width + 1).
    pub b8_stride: i32,
    /// `int h_edge_pos, v_edge_pos`.
    pub h_edge_pos: i32,
    pub v_edge_pos: i32,
    /// `int mb_num`.
    pub mb_num: i32,
    /// `ptrdiff_t linesize`.
    pub linesize: isize,
    /// `ptrdiff_t uvlinesize`.
    pub uvlinesize: isize,
    /// `struct AVRefStructPool *picture_pool`.
    pub picture_pool: Option<Rc<AVRefStructPool<MPVPicture>>>,

    /// `BufferPoolContext buffer_pools`.
    pub buffer_pools: BufferPoolContext,

    /// `int start_mb_y`.
    pub start_mb_y: i32,
    /// `int end_mb_y`.
    pub end_mb_y: i32,
    /// union { `thread_context[MAX_THREADS]`; `mpeg12_contexts`;
    /// `enc_contexts` } — only the `thread_context` member is modelled.
    /// Index 0 is `None` (C self-pointer `s`, see module docs).
    pub thread_context: [Option<Rc<RefCell<MpegEncContext>>>; MAX_THREADS],
    /// `int slice_context_count`.
    pub slice_context_count: i32,

    /// `MPVWorkPicture last_pic`.
    pub last_pic: MPVWorkPicture,
    /// `MPVWorkPicture next_pic`.
    pub next_pic: MPVWorkPicture,
    /// `MPVWorkPicture cur_pic`.
    pub cur_pic: MPVWorkPicture,

    /// `int16_t *dc_val_base`.
    pub dc_val_base: Vec<i16>,
    /// `const uint8_t *y_dc_scale_table` (codec-supplied).
    pub y_dc_scale_table: &'static [u8],
    /// `const uint8_t *c_dc_scale_table` (codec-supplied).
    pub c_dc_scale_table: &'static [u8],
    /// `const uint8_t *chroma_qscale_table`.
    pub chroma_qscale_table: &'static [u8],
    /// `uint8_t *coded_block_base`.
    pub coded_block_base: Vec<u8>,
    /// `uint8_t *coded_block` (offset into `coded_block_base`).
    pub coded_block: usize,
    /// `int16_t (*ac_val_base)[16]`.
    pub ac_val_base: Vec<[i16; 16]>,
    /// `int16_t *dc_val` (offset into `dc_val_base`).
    pub dc_val: usize,
    /// `int16_t (*ac_val)[16]` (offset into `ac_val_base`).
    pub ac_val: usize,
    /// `int mb_skipped`.
    pub mb_skipped: i32,
    /// `uint8_t *mbskip_table`.
    pub mbskip_table: Vec<u8>,
    /// `uint8_t *mbintra_table`.
    pub mbintra_table: Vec<u8>,
    /// `uint8_t *cbp_table`.
    pub cbp_table: Vec<u8>,
    /// `uint8_t *pred_dir_table`.
    pub pred_dir_table: Vec<u8>,

    /// `ScratchpadContext sc`.
    pub sc: ScratchpadContext,

    /// `int qscale`.
    pub qscale: i32,
    /// `int chroma_qscale`.
    pub chroma_qscale: i32,
    /// `enum AVPictureType pict_type`.
    pub pict_type: i32,
    /// `int droppable`.
    pub droppable: i32,

    /// `BlockDSPContext bdsp`.
    pub bdsp: BlockDSPContext,
    /// `H264ChromaContext h264chroma`.
    pub h264chroma: H264ChromaContext,
    /// `HpelDSPContext hdsp`.
    pub hdsp: HpelDSPContext,
    /// `IDCTDSPContext idsp`.
    pub idsp: IDCTDSPContext,
    /// `QpelDSPContext qdsp`.
    pub qdsp: QpelDSPContext,
    /// `VideoDSPContext vdsp`.
    pub vdsp: VideoDSPContext,
    // C: H263DSPContext h263dsp;  (not modelled — no such type in the
    // crate yet; mpegvideo.c never touches it)
    /// `int16_t (*p_field_mv_table_base)[2]`.
    pub p_field_mv_table_base: Vec<[i16; 2]>,
    /// `int16_t (*p_field_mv_table[2][2])[2]` (offsets into
    /// `p_field_mv_table_base`).
    pub p_field_mv_table: [[usize; 2]; 2],

    /// `int mv_dir`.
    pub mv_dir: i32,
    /// `int mv_type`.
    pub mv_type: i32,
    /// `int mv[2][4][2]`.
    pub mv: [[[i32; 2]; 4]; 2],
    /// `int field_select[2][2]`.
    pub field_select: [[i32; 2]; 2],
    /// `int last_mv[2][2][2]`.
    pub last_mv: [[[i32; 2]; 2]; 2],
    /// `int16_t direct_scale_mv[2][64]`.
    pub direct_scale_mv: [[i16; 64]; 2],

    /// `int no_rounding`.
    pub no_rounding: i32,

    /* macroblock layer */
    /// `int mb_x, mb_y`.
    pub mb_x: i32,
    pub mb_y: i32,
    /// `int mb_intra`.
    pub mb_intra: i32,

    /// `int block_index[6]`.
    pub block_index: [i32; 6],
    /// `int block_wrap[6]`.
    pub block_wrap: [i32; 6],
    /// `uint8_t *dest[3]` (byte offsets from `cur_pic.data[i]`; `isize`
    /// because `mb_x == 0` yields a negative offset).
    pub dest: [isize; 3],

    /// `int *mb_index2xy`.
    pub mb_index2xy: Vec<i32>,

    /** matrix transmitted in the bitstream */
    /// `DECLARE_ALIGNED(16, uint16_t, intra_matrix)[64]`.
    pub intra_matrix: [u16; 64],
    /// `DECLARE_ALIGNED(16, uint16_t, chroma_intra_matrix)[64]`.
    pub chroma_intra_matrix: [u16; 64],
    /// `DECLARE_ALIGNED(16, uint16_t, inter_matrix)[64]`.
    pub inter_matrix: [u16; 64],
    /// `DECLARE_ALIGNED(16, uint16_t, chroma_inter_matrix)[64]`.
    pub chroma_inter_matrix: [u16; 64],

    /* error concealment / resync */
    /// `int resync_mb_x`.
    pub resync_mb_x: i32,
    /// `int resync_mb_y`.
    pub resync_mb_y: i32,

    /* H.261 specific */
    /// `int mtype`.
    pub mtype: i32,

    /* H.263 specific */
    /// `int obmc`.
    pub obmc: i32,

    /* H.263+ specific */
    /// `int h263_aic_dir`.
    pub h263_aic_dir: i32,

    /* MPEG-4 specific */
    /// `int studio_profile`.
    pub studio_profile: i32,
    /// `int last_time_base`.
    pub last_time_base: i32,
    /// `int time_base`.
    pub time_base: i32,
    /// `int64_t time`.
    pub time: i64,
    /// `int64_t last_non_b_time`.
    pub last_non_b_time: i64,
    /// `uint16_t pp_time`.
    pub pp_time: u16,
    /// `uint16_t pb_time`.
    pub pb_time: u16,
    /// `uint16_t pp_field_time`.
    pub pp_field_time: u16,
    /// `uint16_t pb_field_time`.
    pub pb_field_time: u16,
    /// `int mcsel`.
    pub mcsel: i32,
    /// `int quarter_sample`.
    pub quarter_sample: i32,
    /// `int low_delay`.
    pub low_delay: i32,

    /* MSMPEG4 specific */
    /// `int first_slice_line`.
    pub first_slice_line: i32,
    /// `enum { MSMP4_* } msmpeg4_version`.
    pub msmpeg4_version: i32,
    /// `int inter_intra_pred`.
    pub inter_intra_pred: i32,
    /// `int mspel`.
    pub mspel: i32,

    /* MPEG-2-specific */
    /// `int progressive_sequence`.
    pub progressive_sequence: i32,
    /// `int mpeg_f_code[2][2]`.
    pub mpeg_f_code: [[i32; 2]; 2],

    /// `int picture_structure` (PICT_*).
    pub picture_structure: i32,

    /// `int intra_dc_precision`.
    pub intra_dc_precision: i32,
    /// `int frame_pred_frame_dct`.
    pub frame_pred_frame_dct: i32,
    /// `int top_field_first`.
    pub top_field_first: i32,
    /// `int concealment_motion_vectors`.
    pub concealment_motion_vectors: i32,
    /// `int q_scale_type`.
    pub q_scale_type: i32,
    /// `int intra_vlc_format`.
    pub intra_vlc_format: i32,
    /// `int alternate_scan`.
    pub alternate_scan: i32,
    /// `int repeat_first_field`.
    pub repeat_first_field: i32,
    /// `int chroma_420_type`.
    pub chroma_420_type: i32,
    /// `int chroma_format`.
    pub chroma_format: i32,
    /// `int chroma_x_shift`.
    pub chroma_x_shift: i32,
    /// `int chroma_y_shift`.
    pub chroma_y_shift: i32,

    /// `int progressive_frame`.
    pub progressive_frame: i32,
    /// `int full_pel[2]`.
    pub full_pel: [i32; 2],
    /// `int interlaced_dct`.
    pub interlaced_dct: i32,
    /// `int first_field`.
    pub first_field: i32,

    /// `void (*dct_unquantize_intra)(...)`.
    pub dct_unquantize_intra: Option<DctUnquantizeFn>,
    /// `void (*dct_unquantize_inter)(...)`.
    pub dct_unquantize_inter: Option<DctUnquantizeFn>,

    /// `int context_reinit`.
    pub context_reinit: i32,

    /// `unsigned slice_ctx_size`.
    pub slice_ctx_size: u32,

    /// `ERContext er`.
    pub er: ERContext,
}

impl Default for MpegEncContext {
    fn default() -> Self {
        // `[T; 64]: Default` is not implemented by std (arrays > 32), so the
        // quant matrices and `direct_scale_mv` are initialised explicitly.
        Self {
            y_dc_scale: 0,
            c_dc_scale: 0,
            ac_pred: 0,
            block_last_index: [0; 12],
            h263_aic: 0,
            inter_scantable: ScanTable::default(),
            intra_scantable: ScanTable::default(),
            avctx: AvctxHandle::default(),
            width: 0,
            height: 0,
            out_format: OutputFormat::FmtMpeg1,
            h263_pred: 0,
            codec_id: 0,
            encoding: 0,
            workaround_bugs: 0,
            codec_tag: 0,
            context_initialized: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            b8_stride: 0,
            h_edge_pos: 0,
            v_edge_pos: 0,
            mb_num: 0,
            linesize: 0,
            uvlinesize: 0,
            picture_pool: None,
            buffer_pools: BufferPoolContext::default(),
            start_mb_y: 0,
            end_mb_y: 0,
            thread_context: std::array::from_fn(|_| None),
            slice_context_count: 0,
            last_pic: MPVWorkPicture::default(),
            next_pic: MPVWorkPicture::default(),
            cur_pic: MPVWorkPicture::default(),
            dc_val_base: Vec::new(),
            y_dc_scale_table: &[],
            c_dc_scale_table: &[],
            chroma_qscale_table: &[],
            coded_block_base: Vec::new(),
            coded_block: 0,
            ac_val_base: Vec::new(),
            dc_val: 0,
            ac_val: 0,
            mb_skipped: 0,
            mbskip_table: Vec::new(),
            mbintra_table: Vec::new(),
            cbp_table: Vec::new(),
            pred_dir_table: Vec::new(),
            sc: ScratchpadContext::default(),
            qscale: 0,
            chroma_qscale: 0,
            pict_type: 0,
            droppable: 0,
            bdsp: BlockDSPContext::default(),
            h264chroma: H264ChromaContext::default(),
            hdsp: HpelDSPContext::default(),
            idsp: IDCTDSPContext::default(),
            qdsp: QpelDSPContext::default(),
            vdsp: VideoDSPContext::default(),
            p_field_mv_table_base: Vec::new(),
            p_field_mv_table: [[0; 2]; 2],
            mv_dir: 0,
            mv_type: 0,
            mv: [[[0; 2]; 4]; 2],
            field_select: [[0; 2]; 2],
            last_mv: [[[0; 2]; 2]; 2],
            direct_scale_mv: [[0i16; 64]; 2],
            no_rounding: 0,
            mb_x: 0,
            mb_y: 0,
            mb_intra: 0,
            block_index: [0; 6],
            block_wrap: [0; 6],
            dest: [0; 3],
            mb_index2xy: Vec::new(),
            intra_matrix: [0u16; 64],
            chroma_intra_matrix: [0u16; 64],
            inter_matrix: [0u16; 64],
            chroma_inter_matrix: [0u16; 64],
            resync_mb_x: 0,
            resync_mb_y: 0,
            mtype: 0,
            obmc: 0,
            h263_aic_dir: 0,
            studio_profile: 0,
            last_time_base: 0,
            time_base: 0,
            time: 0,
            last_non_b_time: 0,
            pp_time: 0,
            pb_time: 0,
            pp_field_time: 0,
            pb_field_time: 0,
            mcsel: 0,
            quarter_sample: 0,
            low_delay: 0,
            first_slice_line: 0,
            msmpeg4_version: 0,
            inter_intra_pred: 0,
            mspel: 0,
            progressive_sequence: 0,
            mpeg_f_code: [[0; 2]; 2],
            picture_structure: 0,
            intra_dc_precision: 0,
            frame_pred_frame_dct: 0,
            top_field_first: 0,
            concealment_motion_vectors: 0,
            q_scale_type: 0,
            intra_vlc_format: 0,
            alternate_scan: 0,
            repeat_first_field: 0,
            chroma_420_type: 0,
            chroma_format: 0,
            chroma_x_shift: 0,
            chroma_y_shift: 0,
            progressive_frame: 0,
            full_pel: [0; 2],
            interlaced_dct: 0,
            first_field: 0,
            dct_unquantize_intra: None,
            dct_unquantize_inter: None,
            context_reinit: 0,
            slice_ctx_size: 0,
            er: ERContext::default(),
        }
    }
}

// ============================================================================
// libavcodec/mpegvideo.c — gray16 / gray8 / dsp_init
// ============================================================================

/// `static void gray16(uint8_t *dst, const uint8_t *src, ptrdiff_t linesize,
/// int h)` — fill 16-byte rows with 128 (the `FF_DEBUG_NOMC` stub).
///
/// Rows are filled `h-1 .. 0` (the C `while (h--)` decrements first).
/// Panics on a negative row offset or a too-short `dst` (C would write out
/// of bounds / before the buffer).
pub fn gray16(dst: &mut [u8], _src: &[u8], linesize: isize, h: i32) {
    let mut h = h;
    while h > 0 {
        h -= 1;
        let off = (h as isize).wrapping_mul(linesize);
        assert!(
            off >= 0,
            "negative line_size row offset {off} cannot be addressed by a Rust slice"
        );
        let off = off as usize;
        dst[off..off + 16].fill(128);
    }
}

/// `static void gray8(uint8_t *dst, const uint8_t *src, ptrdiff_t linesize,
/// int h)` — fill 8-byte rows with 128.
pub fn gray8(dst: &mut [u8], _src: &[u8], linesize: isize, h: i32) {
    let mut h = h;
    while h > 0 {
        h -= 1;
        let off = (h as isize).wrapping_mul(linesize);
        assert!(
            off >= 0,
            "negative line_size row offset {off} cannot be addressed by a Rust slice"
        );
        let off = off as usize;
        dst[off..off + 8].fill(128);
    }
}

/// `static av_cold void dsp_init(MpegEncContext *s)` — init common dct for
/// both encoder and decoder.
fn dsp_init(s: &mut MpegEncContext) {
    let flags = s.avctx.borrow().flags();
    let bits_per_raw_sample = s.avctx.borrow().option_int("bits_per_raw_sample") as i32;
    ff_blockdsp_init(&mut s.bdsp);
    ff_hpeldsp_init(&mut s.hdsp, flags as i32);
    ff_videodsp_init(&mut s.vdsp, bits_per_raw_sample);

    if s.avctx.borrow().option_int("debug") & FF_DEBUG_NOMC != 0 {
        for i in 0..4 {
            s.hdsp.avg_pixels_tab[0][i] = gray16;
            s.hdsp.put_pixels_tab[0][i] = gray16;
            s.hdsp.put_no_rnd_pixels_tab[0][i] = Some(gray16);

            s.hdsp.avg_pixels_tab[1][i] = gray8;
            s.hdsp.put_pixels_tab[1][i] = gray8;
            s.hdsp.put_no_rnd_pixels_tab[1][i] = Some(gray8);
        }
    }
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_mpv_idct_init / ff_init_scantable
// ============================================================================

/// `av_cold void ff_mpv_idct_init(MpegEncContext *s)`.
pub fn ff_mpv_idct_init(s: &mut MpegEncContext) {
    if s.codec_id == AV_CODEC_ID_MPEG4 {
        // C: int field; the crate's IDCTDSPContext uses bool.
        s.idsp.mpeg4_studio_profile = s.studio_profile != 0;
    }
    {
        let avctx = s.avctx.borrow();
        ff_idctdsp_init(&mut s.idsp, &avctx);
    }

    /* load & permutate scantables
     * note: only wmv uses different ones
     */
    if s.alternate_scan != 0 {
        ff_init_scantable(
            &s.idsp.idct_permutation,
            &mut s.inter_scantable,
            &ALTERNATE_VERTICAL_SCAN,
        );
        ff_init_scantable(
            &s.idsp.idct_permutation,
            &mut s.intra_scantable,
            &ALTERNATE_VERTICAL_SCAN,
        );
    } else {
        ff_init_scantable(
            &s.idsp.idct_permutation,
            &mut s.inter_scantable,
            &FF_ZIGZAG_DIRECT,
        );
        ff_init_scantable(
            &s.idsp.idct_permutation,
            &mut s.intra_scantable,
            &FF_ZIGZAG_DIRECT,
        );
    }
}

/// `av_cold void ff_init_scantable(const uint8_t *permutation, ScanTable *st,
/// const uint8_t *src_scantable)` — from `libavcodec/mpegvideo_unquantize.c`
/// (release/9.1), where upstream defines it.
pub fn ff_init_scantable(
    permutation: &[u8; 64],
    st: &mut ScanTable,
    src_scantable: &'static [u8; 64],
) {
    st.scantable = Some(src_scantable);

    let mut end = -1i32;
    for i in 0..64 {
        let j = src_scantable[i] as usize;
        st.permutated[i] = permutation[j];
        if permutation[j] as i32 > end {
            end = permutation[j] as i32;
        }
        st.raster_end[i] = end as u8;
    }
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_mpv_init_duplicate_contexts /
// free_duplicate_context(s) / ff_update_duplicate_context
// ============================================================================

/// `av_cold int ff_mpv_init_duplicate_contexts(MpegEncContext *s)`.
///
/// C uses `av_memdup(s, slice_ctx_size)` — a shallow bitwise copy. The Rust
/// port clones the context (deep-copying the `Vec` buffers, see module
/// docs); `slice_ctx_size` is not observable.
pub fn ff_mpv_init_duplicate_contexts(s: &mut MpegEncContext) -> i32 {
    let nb_slices = s.slice_context_count;
    for i in 1..nb_slices {
        let mut dup = s.clone();
        dup.start_mb_y = (s.mb_height * i + nb_slices / 2) / nb_slices;
        dup.end_mb_y = (s.mb_height * (i + 1) + nb_slices / 2) / nb_slices;
        s.thread_context[i as usize] = Some(Rc::new(RefCell::new(dup)));
    }
    s.start_mb_y = 0;
    s.end_mb_y = if nb_slices > 1 {
        (s.mb_height + nb_slices / 2) / nb_slices
    } else {
        s.mb_height
    };
    0
}

/// `static av_cold void free_duplicate_context(MpegEncContext *s)`.
fn free_duplicate_context(s: &mut MpegEncContext) {
    s.sc.edge_emu_buffer = None;
    s.sc.scratchpad_buf = None;
    s.sc.obmc_scratchpad = None;
    s.sc.linesize = 0;
}

/// `static av_cold void free_duplicate_contexts(MpegEncContext *s)`.
///
/// C frees each duplicate's scratch buffers and then the context itself
/// (`av_freep`). Dropping the `Rc<RefCell<MpegEncContext>>` handle releases
/// the duplicate; shared buffers survive via their owners.
fn free_duplicate_contexts(s: &mut MpegEncContext) {
    for i in 1..s.slice_context_count.max(0) as usize {
        s.thread_context[i] = None;
    }
    free_duplicate_context(s);
}

/// `int ff_update_duplicate_context(MpegEncContext *dst, const MpegEncContext
/// *src)`.
///
/// C backs up `dst`'s `sc` / `start_mb_y` / `end_mb_y` / `dc_val` /
/// `ac_val`, `memcpy`s `src` over `dst`, restores the backed-up fields and
/// (re)allocates `dst`'s scratch buffers. The Rust port reproduces this with
/// a `Clone` (deep-copying the buffers, see module docs).
pub fn ff_update_duplicate_context(dst: &mut MpegEncContext, src: &MpegEncContext) -> i32 {
    let sc = dst.sc.clone();
    let start_mb_y = dst.start_mb_y;
    let end_mb_y = dst.end_mb_y;
    let dc_val = dst.dc_val;
    let ac_val = dst.ac_val;
    *dst = src.clone();
    dst.sc = sc;
    dst.start_mb_y = start_mb_y;
    dst.end_mb_y = end_mb_y;
    dst.dc_val = dc_val;
    dst.ac_val = ac_val;

    let ret = ff_mpv_framesize_alloc(&dst.avctx.borrow(), &mut dst.sc, dst.linesize as i32);
    if ret < 0 {
        let avctx = dst.avctx.borrow();
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "failed to allocate context scratch buffers.\n",
        );
        return ret;
    }
    0
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_mpv_common_defaults / free_buffer_pools
// ============================================================================

/// `av_cold void ff_mpv_common_defaults(MpegEncContext *s)` — set the given
/// `MpegEncContext` to common defaults (same for encoding and decoding).
pub fn ff_mpv_common_defaults(s: &mut MpegEncContext) {
    s.chroma_qscale_table = &DEFAULT_CHROMA_QSCALE_TABLE;
    s.progressive_frame = 1;
    s.progressive_sequence = 1;
    s.picture_structure = PICT_FRAME;

    s.slice_context_count = 1;
}

/// `static av_cold void free_buffer_pools(BufferPoolContext *pools)`.
fn free_buffer_pools(pools: &mut BufferPoolContext) {
    // av_refstruct_pool_uninit(): drop this context's pool handles. The pool
    // itself is released once every outstanding entry is returned (C's
    // refcounted pool inner).
    pools.mbskip_table_pool = None;
    pools.qscale_table_pool = None;
    pools.mb_type_pool = None;
    pools.motion_val_pool = None;
    pools.ref_index_pool = None;
    pools.alloc_mb_height = 0;
    pools.alloc_mb_width = 0;
    pools.alloc_mb_stride = 0;
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_mpv_init_context_frame
// ============================================================================

/// `av_cold int ff_mpv_init_context_frame(MpegEncContext *s)`.
///
/// Allocates the resolution-dependent tables. The allocation order and
/// sizes are the upstream ones (error paths return `AVERROR(ENOMEM)` where
/// the crate's allocator exposes failure).
pub fn ff_mpv_init_context_frame(s: &mut MpegEncContext) -> i32 {
    // HAVE_THREADS && (avctx->active_thread_type & FF_THREAD_SLICE): the
    // crate has no slice-threading framework, so active_thread_type is
    // always 0 and nb_slices starts at 1.
    let mut nb_slices: i32 = 1;
    let encoding = s.encoding;
    let codec_id = s.codec_id;
    let progressive_sequence = s.progressive_sequence;
    let msmpeg4_version = s.msmpeg4_version;
    let h263_pred = s.h263_pred;
    let h263_aic = s.h263_aic;
    let out_format = s.out_format;
    let width = s.width;
    let height = s.height;
    let (avctx_flags, avctx_export_side_data, avctx_slices) = {
        let avctx = s.avctx.borrow();
        (
            avctx.flags(),
            avctx.option_int("export_side_data"),
            avctx.option_int("slices"),
        )
    };

    if encoding != 0 && avctx_slices != 0 {
        nb_slices = avctx_slices as i32;
    }

    if codec_id == AV_CODEC_ID_MPEG2VIDEO && progressive_sequence == 0 {
        s.mb_height = (height + 31) / 32 * 2;
    } else {
        s.mb_height = (height + 15) / 16;
    }

    if nb_slices > MAX_THREADS as i32 || (nb_slices > s.mb_height && s.mb_height != 0) {
        let max_slices = if s.mb_height != 0 {
            (MAX_THREADS as i32).min(s.mb_height)
        } else {
            MAX_THREADS as i32
        };
        let avctx = s.avctx.borrow();
        av_log(
            Some(&avctx.opts),
            AV_LOG_WARNING,
            &format!(
                "too many threads/slices ({nb_slices}), reducing to {max_slices}\n"
            ),
        );
        nb_slices = max_slices;
    }

    s.slice_context_count = nb_slices;

    /* VC-1 can change from being progressive to interlaced on a per-frame
     * basis. We therefore allocate certain buffers so big that they work
     * in both instances. */
    let mb_height = if msmpeg4_version == MSMP4_VC1 {
        ffalign(s.mb_height, 2)
    } else {
        s.mb_height
    };

    s.mb_width = (width + 15) / 16;
    s.mb_stride = s.mb_width + 1;
    s.b8_stride = s.mb_width * 2 + 1;
    let mb_array_size = mb_height * s.mb_stride;
    let mv_table_size = (mb_height + 2) * s.mb_stride + 1;

    /* set default edge pos, will be overridden
     * in decode_header if needed */
    s.h_edge_pos = s.mb_width * 16;
    s.v_edge_pos = s.mb_height * 16;

    s.mb_num = s.mb_width * s.mb_height;

    s.block_wrap[0] = s.b8_stride;
    s.block_wrap[1] = s.b8_stride;
    s.block_wrap[2] = s.b8_stride;
    s.block_wrap[3] = s.b8_stride;
    s.block_wrap[4] = s.mb_stride;
    s.block_wrap[5] = s.mb_stride;

    let y_size = s.b8_stride * (2 * mb_height + 1);
    let c_size = s.mb_stride * (mb_height + 1);
    let yc_size = y_size + 2 * c_size;

    // if (!FF_ALLOCZ_TYPED_ARRAY(s->mb_index2xy, s->mb_num + 1))
    //     return AVERROR(ENOMEM);
    let mut mb_index2xy = vec![0i32; (s.mb_num + 1) as usize];
    for y in 0..s.mb_height {
        for x in 0..s.mb_width {
            mb_index2xy[(x + y * s.mb_width) as usize] = x + y * s.mb_stride;
        }
    }

    mb_index2xy[(s.mb_height * s.mb_width) as usize] =
        (s.mb_height - 1) * s.mb_stride + s.mb_width; // FIXME really needed?
    s.mb_index2xy = mb_index2xy;

    if codec_id == AV_CODEC_ID_MPEG4 || (avctx_flags & AV_CODEC_FLAG_INTERLACED_ME) != 0 {
        /* interlaced direct mode decoding tables */
        // int16_t (*tmp)[2] = av_calloc(mv_table_size, 4 * sizeof(*tmp));
        // NB: upstream allocates exactly 4*mv_table_size elements but then
        // skips mb_stride+1 of them, so the last table runs mb_stride+1
        // elements past the allocation (see module docs "Traps").
        let base = vec![[0i16; 2]; (mv_table_size * 4) as usize];
        let mut off = (s.mb_stride + 1) as usize;
        for i in 0..2 {
            for j in 0..2 {
                s.p_field_mv_table[i][j] = off;
                off += mv_table_size as usize;
            }
        }
        s.p_field_mv_table_base = base;
        if codec_id == AV_CODEC_ID_MPEG4 {
            // ALLOC_POOL(mbskip_table, mb_array_size + 2,
            //            !s->encoding ? AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME : 0);
            let Some(pool) = alloc_byte_pool((mb_array_size + 2) as usize, encoding == 0) else {
                return averror(ENOMEM);
            };
            s.buffer_pools.mbskip_table_pool = Some(pool);
            if encoding == 0 {
                /* cbp, pred_dir */
                s.cbp_table = vec![0u8; mb_array_size as usize];
                s.pred_dir_table = vec![0u8; mb_array_size as usize];
            }
        }
    }

    if msmpeg4_version >= MSMP4_V3 {
        s.coded_block_base = vec![0u8; y_size as usize];
        s.coded_block = (s.b8_stride + 1) as usize;
    }

    if h263_pred != 0 || h263_aic != 0 || encoding == 0 {
        // When encoding, each slice (and therefore each thread)
        // gets its own ac_val and dc_val buffers in order to avoid
        // races.
        let mut allslice_yc_size = yc_size as usize
            * if encoding != 0 {
                nb_slices as usize
            } else {
                1
            };
        if out_format == OutputFormat::FmtH263 {
            /* ac values */
            s.ac_val_base = vec![[0i16; 16]; allslice_yc_size];
            s.ac_val = (s.b8_stride + 1) as usize;
        }

        /* dc values */
        // MN: we need these for error resilience of intra-frames
        // Allocating them unconditionally for decoders also means
        // that we don't need to reinitialize when e.g. h263_aic changes.

        // y_size and therefore yc_size is always odd; allocate one element
        // more for each encoder slice in order to be able to align each slice's
        // dc_val to four in order to use aligned stores when cleaning dc_val.
        allslice_yc_size += if encoding != 0 {
            nb_slices as usize
        } else {
            0
        };
        // FF_ALLOC_TYPED_ARRAY (uninitialised) followed by an explicit
        // 1024 fill of every element.
        s.dc_val_base = vec![1024i16; allslice_yc_size];
        s.dc_val = (s.b8_stride + 1) as usize;
    }

    // Note the + 1 is for a quicker MPEG-4 slice_end detection
    s.mbskip_table = vec![0u8; (mb_array_size + 2) as usize];
    /* which mb is an intra block,  init macroblock skip table */
    s.mbintra_table = vec![0u8; mb_array_size as usize];

    // ALLOC_POOL(qscale_table, mv_table_size, 0);
    let Some(pool) = alloc_byte_pool(mv_table_size as usize, false) else {
        return averror(ENOMEM);
    };
    s.buffer_pools.qscale_table_pool = Some(pool);
    // ALLOC_POOL(mb_type, mv_table_size * sizeof(uint32_t), 0);
    let Some(pool) = alloc_byte_pool((mv_table_size * 4) as usize, false) else {
        return averror(ENOMEM);
    };
    s.buffer_pools.mb_type_pool = Some(pool);

    if out_format == OutputFormat::FmtH263
        || encoding != 0
        || (avctx_export_side_data & AV_CODEC_EXPORT_DATA_MVS) != 0
    {
        let b8_array_size = s.b8_stride * mb_height * 2;
        let mv_size = 2 * (b8_array_size + 4) * 2; // sizeof(int16_t)
        let ref_index_size = 4 * mb_array_size;

        /* FIXME: The output of H.263 with OBMC depends upon
         * the earlier content of the buffer; therefore we set
         * the flags to always reset returned buffers here. */
        // ALLOC_POOL(motion_val, mv_size, AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME);
        let Some(pool) = alloc_byte_pool(mv_size as usize, true) else {
            return averror(ENOMEM);
        };
        s.buffer_pools.motion_val_pool = Some(pool);
        // ALLOC_POOL(ref_index, ref_index_size, 0);
        let Some(pool) = alloc_byte_pool(ref_index_size as usize, false) else {
            return averror(ENOMEM);
        };
        s.buffer_pools.ref_index_pool = Some(pool);
    }
    s.buffer_pools.alloc_mb_width = s.mb_width;
    s.buffer_pools.alloc_mb_height = mb_height;
    s.buffer_pools.alloc_mb_stride = s.mb_stride;

    // return !CONFIG_MPEGVIDEODEC || s->encoding ? 0 : ff_mpeg_er_init(s);
    if encoding != 0 {
        0
    } else {
        ff_mpeg_er_init(s)
    }
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_mpv_common_init / ff_mpv_free_context_frame /
// ff_mpv_common_end
// ============================================================================

/// `av_cold int ff_mpv_common_init(MpegEncContext *s)` — init common
/// structure for both encoder and decoder. This assumes that some variables
/// like width/height are already set.
pub fn ff_mpv_common_init(s: &mut MpegEncContext) -> i32 {
    {
        let avctx = s.avctx.borrow();
        if avctx.pix_fmt() == AV_PIX_FMT_NONE {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                "decoding to AV_PIX_FMT_NONE is not supported.\n",
            );
            return averror(EINVAL);
        }

        if (s.width != 0 || s.height != 0)
            && av_image_check_size(s.width as u32, s.height as u32) < 0
        {
            return averror(EINVAL);
        }
    }

    dsp_init(s);

    /* set chroma shifts */
    let pix_fmt = s.avctx.borrow().pix_fmt();
    let ret = match av_pix_fmt_get_chroma_sub_sample(pix_fmt) {
        Some((x, y)) => {
            s.chroma_x_shift = x;
            s.chroma_y_shift = y;
            0
        }
        None => averror(ENOSYS),
    };
    if ret != 0 {
        return ret;
    }

    let ret = ff_mpv_init_context_frame(s);
    if ret < 0 {
        ff_mpv_common_end(s);
        return ret;
    }

    s.context_initialized = 1;
    // C: s->thread_context[0] = s;  (self-pointer; see thread_context docs)
    s.thread_context[0] = None;

    // if (!s->encoding) { ... }
    if s.encoding == 0 {
        let ret = ff_mpv_init_duplicate_contexts(s);
        if ret < 0 {
            ff_mpv_common_end(s);
            return ret;
        }
    }

    0
}

/// `av_cold void ff_mpv_free_context_frame(MpegEncContext *s)`.
pub fn ff_mpv_free_context_frame(s: &mut MpegEncContext) {
    free_duplicate_contexts(s);

    free_buffer_pools(&mut s.buffer_pools);
    s.p_field_mv_table_base = Vec::new();
    s.p_field_mv_table = [[0usize; 2]; 2];

    s.ac_val_base = Vec::new();
    s.dc_val_base = Vec::new();
    s.coded_block_base = Vec::new();
    s.mbintra_table = Vec::new();
    s.cbp_table = Vec::new();
    s.pred_dir_table = Vec::new();

    s.mbskip_table = Vec::new();

    s.er.error_status_table = Vec::new();
    s.er.er_temp_buffer = Vec::new();
    s.mb_index2xy = Vec::new();

    s.linesize = 0;
    s.uvlinesize = 0;
}

/// `av_cold void ff_mpv_common_end(MpegEncContext *s)`.
pub fn ff_mpv_common_end(s: &mut MpegEncContext) {
    ff_mpv_free_context_frame(s);
    if s.slice_context_count > 1 {
        s.slice_context_count = 1;
    }

    ff_mpv_unref_picture(&mut s.last_pic);
    ff_mpv_unref_picture(&mut s.cur_pic);
    ff_mpv_unref_picture(&mut s.next_pic);

    s.context_initialized = 0;
    s.context_reinit = 0;
    s.linesize = 0;
    s.uvlinesize = 0;
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_clean_intra_table_entries
// ============================================================================

/// `void ff_clean_intra_table_entries(MpegEncContext *s)` — clean dc, ac for
/// the current non-intra MB.
pub fn ff_clean_intra_table_entries(s: &mut MpegEncContext) {
    let wrap = s.b8_stride;
    let xy = s.block_index[0];
    /* chroma */
    let uxy = s.block_index[4];
    let vxy = s.block_index[5];

    // AV_WN32A(dc_val + xy,        1024 << 16 | 1024);
    // AV_WN32 (dc_val + xy + wrap, 1024 << 16 | 1024);
    // dc_val[uxy] = dc_val[vxy] = 1024;
    // A native-endian 32-bit store of two 1024 i16 writes dc_val[k] and
    // dc_val[k + 1].
    {
        let off = s.dc_val;
        let xy = xy as usize;
        let wrap = wrap as usize;
        s.dc_val_base[off + xy] = 1024;
        s.dc_val_base[off + xy + 1] = 1024;
        s.dc_val_base[off + xy + wrap] = 1024;
        s.dc_val_base[off + xy + wrap + 1] = 1024;
        s.dc_val_base[off + uxy as usize] = 1024;
        s.dc_val_base[off + vxy as usize] = 1024;
    }

    /* ac pred */
    // C has no NULL check (callers guarantee out_format == FMT_H263, so
    // ac_val is allocated); skip the AC part when it is not.
    if !s.ac_val_base.is_empty() {
        // av_assume(!((uintptr_t)ac_val & 0xF));  (alignment assumption, no
        // runtime effect)
        // Don't reset the upper-left luma block, as it will only ever be
        // referenced by blocks from the same macroblock.
        let off = s.ac_val;
        let xy = xy as usize;
        let wrap = wrap as usize;
        s.ac_val_base[off + xy + 1].fill(0);
        s.ac_val_base[off + xy + wrap].fill(0);
        s.ac_val_base[off + xy + wrap + 1].fill(0);
        /* ac pred */
        s.ac_val_base[off + uxy as usize].fill(0);
        s.ac_val_base[off + vxy as usize].fill(0);
    }
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_init_block_index
// ============================================================================

/// `void ff_init_block_index(MpegEncContext *s)`.
///
/// Computes `block_index[6]` and `dest[3]` for the *previous* macroblock
/// (`mb_x - 1`); the per-MB `ff_update_block_index` (mpegvideo.h inline)
/// advances `dest` to the current MB. `dest[i]` is a byte offset from
/// `cur_pic.data[i]` and is negative for `mb_x == 0` (the picture border
/// makes it valid in C).
pub fn ff_init_block_index(s: &mut MpegEncContext) {
    let linesize = s.cur_pic.linesize[0]; // not s->linesize as this would be wrong for field pics
    let uvlinesize = s.cur_pic.linesize[1];
    let bits_per_raw_sample = s.avctx.borrow().option_int("bits_per_raw_sample") as i32;
    let lowres = s.avctx.borrow().lowres();
    let width_of_mb = (4 + i32::from(bits_per_raw_sample > 8)) - lowres;
    let height_of_mb = 4 - lowres;

    s.block_index[0] = s.b8_stride * (s.mb_y * 2) - 2 + s.mb_x * 2;
    s.block_index[1] = s.b8_stride * (s.mb_y * 2) - 1 + s.mb_x * 2;
    s.block_index[2] = s.b8_stride * (s.mb_y * 2 + 1) - 2 + s.mb_x * 2;
    s.block_index[3] = s.b8_stride * (s.mb_y * 2 + 1) - 1 + s.mb_x * 2;
    s.block_index[4] =
        s.mb_stride * (s.mb_y + 1) + s.b8_stride * s.mb_height * 2 + s.mb_x - 1;
    s.block_index[5] = s.mb_stride * (s.mb_y + s.mb_height + 2)
        + s.b8_stride * s.mb_height * 2
        + s.mb_x
        - 1;
    // block_index is not used by mpeg2, so it is not affected by chroma_format

    // s->dest[0] = s->cur_pic.data[0] + (int)((s->mb_x - 1U) << width_of_mb);
    // The shift is on unsigned arithmetic: mb_x == 0 wraps to a negative
    // byte offset (C casts the unsigned result back to int).
    let mb_x = s.mb_x as u32;
    let x_off = mb_x
        .wrapping_sub(1)
        .wrapping_shl(width_of_mb as u32) as i32;
    let cx_off = mb_x
        .wrapping_sub(1)
        .wrapping_shl((width_of_mb - s.chroma_x_shift) as u32) as i32;
    s.dest[0] = s.cur_pic.data_offset[0] as isize + x_off as isize;
    s.dest[1] = s.cur_pic.data_offset[1] as isize + cx_off as isize;
    s.dest[2] = s.cur_pic.data_offset[2] as isize + cx_off as isize;

    if s.picture_structure == PICT_FRAME {
        s.dest[0] += (s.mb_y as isize)
            .wrapping_mul(linesize)
            .wrapping_shl(height_of_mb as u32);
        s.dest[1] += (s.mb_y as isize)
            .wrapping_mul(uvlinesize)
            .wrapping_shl((height_of_mb - s.chroma_y_shift) as u32);
        s.dest[2] += (s.mb_y as isize)
            .wrapping_mul(uvlinesize)
            .wrapping_shl((height_of_mb - s.chroma_y_shift) as u32);
    } else {
        s.dest[0] += ((s.mb_y >> 1) as isize)
            .wrapping_mul(linesize)
            .wrapping_shl(height_of_mb as u32);
        s.dest[1] += ((s.mb_y >> 1) as isize)
            .wrapping_mul(uvlinesize)
            .wrapping_shl((height_of_mb - s.chroma_y_shift) as u32);
        s.dest[2] += ((s.mb_y >> 1) as isize)
            .wrapping_mul(uvlinesize)
            .wrapping_shl((height_of_mb - s.chroma_y_shift) as u32);
        debug_assert_eq!(
            s.mb_y & 1,
            if s.picture_structure == PICT_BOTTOM_FIELD {
                1
            } else {
                0
            },
            "av_assert1((s->mb_y&1) == (s->picture_structure == PICT_BOTTOM_FIELD))"
        );
    }
}

// ============================================================================
// libavcodec/mpegvideo.c — ff_set_qscale
// ============================================================================

/// `void ff_set_qscale(MpegEncContext *s, int qscale)` — set qscale and
/// update qscale dependent variables.
pub fn ff_set_qscale(s: &mut MpegEncContext, mut qscale: i32) {
    if qscale < 1 {
        qscale = 1;
    } else if qscale > 31 {
        qscale = 31;
    }

    s.qscale = qscale;
    s.chroma_qscale = s.chroma_qscale_table[qscale as usize] as i32;

    s.y_dc_scale = s.y_dc_scale_table[qscale as usize] as i32;
    s.c_dc_scale = s.c_dc_scale_table[s.chroma_qscale as usize] as i32;
}

// ============================================================================
// libavcodec/mpegpicture.c — ff_mpv_framesize_alloc / ff_mpv_unref_picture
// (local ports; mpegpicture.c is ported separately)
// ============================================================================

/// `int ff_mpv_framesize_alloc(AVCodecContext *avctx, ScratchpadContext *sc,
/// int linesize)` — from `libavcodec/mpegpicture.c` (release/9.1).
pub fn ff_mpv_framesize_alloc(
    avctx: &AVCodecContext,
    sc: &mut ScratchpadContext,
    linesize: i32,
) -> i32 {
    const EMU_EDGE_HEIGHT: i32 = 4 * 70;
    let linesizeabs = linesize.wrapping_abs();
    let alloc_size = ffalign(linesizeabs.wrapping_add(64), 32);

    if linesizeabs <= sc.linesize {
        return 0;
    }

    // C: if (avctx->hwaccel) return 0;  — the crate's AVCodecContext has no
    // hwaccel field (hardware acceleration is not modelled).

    if linesizeabs < 24 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "Image too small, temporary buffers cannot function\n",
        );
        return AVERROR_PATCHWELCOME;
    }

    if av_image_check_size2(
        alloc_size as u32,
        EMU_EDGE_HEIGHT as u32,
        avctx.max_pixels(),
        AV_PIX_FMT_NONE,
    ) < 0
    {
        return averror(ENOMEM);
    }

    sc.edge_emu_buffer = None;
    sc.scratchpad_buf = None;

    // edge emu needs blocksize + filter length - 1
    // (= 17x17 for  halfpel / 21x21 for H.264)
    // VC-1 computes luma and chroma simultaneously and needs 19X19 + 9x9
    // at uvlinesize. It supports only YUV420 so 24x24 is enough
    // linesize * interlaced * MBsize
    // we also use this buffer for encoding in encode_mb_internal() needig an additional 32 lines
    let edge_size = alloc_size.wrapping_mul(EMU_EDGE_HEIGHT) as usize;
    let scratch_size = alloc_size.wrapping_mul(4 * 16 * 2) as usize;
    let edge = av_mallocz(edge_size);
    let scratch = edge.as_ref().and_then(|_| av_mallocz(scratch_size));
    match (edge, scratch) {
        (Some(edge), Some(scratch)) => {
            sc.edge_emu_buffer = Some(edge);
            sc.scratchpad_buf = Some(scratch);
            sc.linesize = linesizeabs;

            sc.obmc_scratchpad = Some(16);
            0
        }
        _ => {
            sc.linesize = 0;
            sc.edge_emu_buffer = None;
            sc.scratchpad_buf = None;
            averror(ENOMEM)
        }
    }
}

/// `void ff_mpv_unref_picture(MPVWorkPicture *pic)` — from
/// `libavcodec/mpegpicture.c` (release/9.1).
pub fn ff_mpv_unref_picture(pic: &mut MPVWorkPicture) {
    // av_refstruct_unref(&pic->ptr);
    pic.ptr = None;
    // memset(pic, 0, sizeof(*pic));
    *pic = MPVWorkPicture::default();
}

// ============================================================================
// libavcodec/error_resilience.c — ff_er_init (local port)
// ============================================================================

/// `static int pix_abs16_c(MPVEncContext *unused, const uint8_t *pix1,
/// const uint8_t *pix2, ptrdiff_t stride, int h)` — the C reference SAD
/// installed by `ff_me_cmp_init` (`me_cmp.c`), used by `ff_er_init`.
fn sad16_c(blk1: &[u8], blk2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let row = (i as isize).wrapping_mul(stride);
        assert!(
            row >= 0,
            "negative stride row offset {row} cannot be addressed by a Rust slice"
        );
        let row = row as usize;
        for x in 0..16 {
            s += (blk1[row + x] as i32 - blk2[row + x] as i32).abs();
        }
    }
    s
}

/// `av_cold int ff_er_init(ERContext *const s)` — from
/// `libavcodec/error_resilience.c` (release/9.1).
pub fn ff_er_init(s: &mut ERContext) -> i32 {
    let mb_array_size = s.mb_height.wrapping_mul(s.mb_stride as i32) as usize;

    // s->error_status_table = av_mallocz(mb_array_size);
    s.error_status_table = vec![0u8; mb_array_size];
    // s->er_temp_buffer = av_malloc_array(mb_array_size, 4*sizeof(int) + 1);
    s.er_temp_buffer = vec![0u8; mb_array_size * (4 * core::mem::size_of::<i32>() + 1)];

    // ff_me_cmp_init(&mecc, s->avctx); s->sad = mecc.sad[0];
    s.sad = Some(sad16_c);

    0
}

// ============================================================================
// libavcodec/mpeg_er.c — ff_mpeg_er_init (local port)
// ============================================================================

/// `av_cold int ff_mpeg_er_init(MpegEncContext *s)` — from
/// `libavcodec/mpeg_er.c` (release/9.1).
///
/// `er.decode_mb` / `er.opaque` are left `None` (C wires
/// `mpeg_er_decode_mb`, which calls `ff_mpv_reconstruct_mb` from
/// `mpegvideo_dec.c`; `error_resilience.c` is ported separately).
pub fn ff_mpeg_er_init(s: &mut MpegEncContext) -> i32 {
    let er = &mut s.er;

    er.avctx = s.avctx.clone();

    er.mb_index2xy = s.mb_index2xy.clone();
    er.mb_num = s.mb_num;
    er.mb_width = s.mb_width;
    er.mb_height = s.mb_height;
    er.mb_stride = s.mb_stride as isize;
    er.b8_stride = s.b8_stride as isize;

    // er->dc_val[0] = s->dc_val;
    // er->dc_val[1] = er->dc_val[0] + s->b8_stride * 2 * alloc_mb_height + s->mb_stride;
    // er->dc_val[2] = er->dc_val[1] + s->mb_stride * (alloc_mb_height + 1);
    let off1 = (s.dc_val as i32)
        .wrapping_add(s.b8_stride.wrapping_mul(2).wrapping_mul(s.buffer_pools.alloc_mb_height))
        .wrapping_add(s.mb_stride);
    let off2 = off1.wrapping_add(
        s.mb_stride
            .wrapping_mul(s.buffer_pools.alloc_mb_height.wrapping_add(1)),
    );
    er.dc_val.off = [s.dc_val, off1 as usize, off2 as usize];

    er.mbskip_table = s.mbskip_table.clone();
    er.mbintra_table = s.mbintra_table.clone();

    // er->decode_mb = mpeg_er_decode_mb;  (not modelled, see docs)
    // er->opaque    = s;                    (C self-pointer, not expressible)

    ff_er_init(er)
}

// ============================================================================
// Unit tests (mirrored by the C-oracle integration tests in
// tests/oracle_video_mpegvideo.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H263, AV_CODEC_ID_MPEG1VIDEO};
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

    fn ctx() -> MpegEncContext {
        let s = MpegEncContext::default();
        s.avctx.borrow_mut().set_pix_fmt(AV_PIX_FMT_YUV420P);
        s
    }

    #[test]
    fn ff_set_qscale_clamps_and_tables() {
        let mut s = ctx();
        s.chroma_qscale_table = &DEFAULT_CHROMA_QSCALE_TABLE;
        s.y_dc_scale_table = &[8u8; 32];
        s.c_dc_scale_table = &[8u8; 32];
        for q in -3..=35 {
            ff_set_qscale(&mut s, q);
            let want = q.clamp(1, 31);
            assert_eq!(s.qscale, want, "qscale {q}");
            assert_eq!(s.chroma_qscale, want, "chroma {q}");
            assert_eq!(s.y_dc_scale, 8, "y_dc {q}");
            assert_eq!(s.c_dc_scale, 8, "c_dc {q}");
        }
    }

    #[test]
    fn ff_set_qscale_h263_aic_tables() {
        let mut s = ctx();
        s.chroma_qscale_table = &crate::h263_tables::H263_CHROMA_QSCALE_TABLE;
        s.y_dc_scale_table = &crate::h263_tables::AIC_DC_SCALE_TABLE;
        s.c_dc_scale_table = &crate::h263_tables::AIC_DC_SCALE_TABLE;
        ff_set_qscale(&mut s, 7);
        assert_eq!((s.qscale, s.chroma_qscale, s.y_dc_scale, s.c_dc_scale), (7, 6, 14, 12));
        ff_set_qscale(&mut s, 31);
        assert_eq!((s.qscale, s.chroma_qscale, s.y_dc_scale, s.c_dc_scale), (31, 15, 62, 30));
    }

    #[test]
    fn ff_init_block_index_frame() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.mb_width = 4;
        s.mb_height = 3;
        s.mb_stride = 5;
        s.b8_stride = 9;
        s.chroma_x_shift = 1;
        s.chroma_y_shift = 1;
        s.picture_structure = PICT_FRAME;
        s.cur_pic.linesize[0] = 64;
        s.cur_pic.linesize[1] = 32;
        s.cur_pic.data_offset = [0x1000, 0x2000, 0x3000];
        s.mb_x = 1;
        s.mb_y = 1;
        ff_init_block_index(&mut s);
        // dest = data_offset + (mb_x - 1) * 16 + mb_y * linesize * 16
        assert_eq!(s.dest, [0x1000 + 1024, 0x2000 + 256, 0x3000 + 256]);
        s.mb_x = 0;
        ff_init_block_index(&mut s);
        assert_eq!(
            s.dest,
            [0x1000 - 16 + 1024, 0x2000 - 8 + 256, 0x3000 - 8 + 256]
        );
    }

    #[test]
    fn ff_init_block_index_field() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.mb_width = 4;
        s.mb_height = 3;
        s.mb_stride = 5;
        s.b8_stride = 9;
        s.chroma_x_shift = 1;
        s.chroma_y_shift = 1;
        s.picture_structure = PICT_BOTTOM_FIELD;
        s.cur_pic.linesize[0] = 64;
        s.cur_pic.linesize[1] = 32;
        s.cur_pic.data_offset = [0, 0, 0];
        s.mb_x = 1;
        s.mb_y = 1;
        ff_init_block_index(&mut s);
        assert_eq!(s.dest, [0, 0, 0]);
        s.mb_y = 3;
        ff_init_block_index(&mut s);
        // (3 >> 1) * 64 << 4 = 1024 (field pictures count field rows)
        assert_eq!(s.dest, [1024, 256, 256]);
    }

    #[test]
    fn ff_init_block_index_lowres_bps() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.mb_width = 4;
        s.mb_height = 3;
        s.mb_stride = 5;
        s.b8_stride = 9;
        s.chroma_x_shift = 1;
        s.chroma_y_shift = 1;
        s.picture_structure = PICT_FRAME;
        s.cur_pic.linesize[0] = 64;
        s.cur_pic.linesize[1] = 32;
        s.cur_pic.data_offset = [0, 0, 0];
        s.mb_x = 1;
        s.mb_y = 0;
        s.avctx.borrow_mut().set_option_int("lowres", 1);
        ff_init_block_index(&mut s);
        // width_of_mb = 4 - 1 = 3, height_of_mb = 3
        assert_eq!(s.dest, [0, 0, 0]);
        s.mb_x = 2;
        ff_init_block_index(&mut s);
        assert_eq!(s.dest, [8, 4, 4]);
        s.avctx.borrow_mut().set_option_int("lowres", 0);
        s.avctx.borrow_mut().set_option_int("bits_per_raw_sample", 10);
        s.mb_x = 1;
        ff_init_block_index(&mut s);
        // width_of_mb = 5
        assert_eq!(s.dest, [0, 0, 0]);
        s.mb_x = 2;
        ff_init_block_index(&mut s);
        assert_eq!(s.dest, [32, 16, 16]);
    }

    #[test]
    fn ff_clean_intra_table_entries_writes() {
        let mut s = ctx();
        s.b8_stride = 9;
        s.mb_stride = 5;
        s.mb_height = 4;
        s.mb_width = 4;
        s.mb_x = 1;
        s.mb_y = 1;
        s.block_index[0] = 9 * (1 * 2) - 2 + 1 * 2;
        s.block_index[1] = 9 * (1 * 2) - 1 + 1 * 2;
        s.block_index[2] = 9 * (1 * 2 + 1) - 2 + 1 * 2;
        s.block_index[3] = 9 * (1 * 2 + 1) - 1 + 1 * 2;
        s.block_index[4] = 5 * (1 + 1) + 9 * 4 * 2 + 1 - 1;
        s.block_index[5] = 5 * (1 + 4 + 2) + 9 * 4 * 2 + 1 - 1;
        s.dc_val_base = vec![-1i16; 512];
        s.dc_val = 10;
        s.ac_val_base = vec![[-1i16; 16]; 512];
        s.ac_val = 10;
        ff_clean_intra_table_entries(&mut s);
        // xy = 18, wrap = 9, uxy = 82, vxy = 107
        assert_eq!(s.dc_val_base[10 + 18], 1024);
        assert_eq!(s.dc_val_base[10 + 19], 1024);
        assert_eq!(s.dc_val_base[10 + 27], 1024);
        assert_eq!(s.dc_val_base[10 + 28], 1024);
        assert_eq!(s.dc_val_base[10 + 82], 1024);
        assert_eq!(s.dc_val_base[10 + 107], 1024);
        assert_eq!(s.dc_val_base[0], -1);
        assert_eq!(s.ac_val_base[10 + 19], [0i16; 16]);
        assert_eq!(s.ac_val_base[10 + 27], [0i16; 16]);
        assert_eq!(s.ac_val_base[10 + 28], [0i16; 16]);
        assert_eq!(s.ac_val_base[10 + 82], [0i16; 16]);
        assert_eq!(s.ac_val_base[10 + 107], [0i16; 16]);
        assert_eq!(s.ac_val_base[10 + 18], [-1i16; 16]);
    }

    #[test]
    fn ff_mpv_init_context_frame_basic() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.codec_id = AV_CODEC_ID_MPEG2VIDEO;
        s.encoding = 0;
        s.progressive_sequence = 1;
        assert_eq!(ff_mpv_init_context_frame(&mut s), 0);
        assert_eq!(s.mb_width, 4);
        assert_eq!(s.mb_height, 3);
        assert_eq!(s.mb_stride, 5);
        assert_eq!(s.b8_stride, 9);
        assert_eq!(s.h_edge_pos, 64);
        assert_eq!(s.v_edge_pos, 48);
        assert_eq!(s.mb_num, 12);
        assert_eq!(s.slice_context_count, 1);
        assert_eq!(s.block_wrap, [9, 9, 9, 9, 5, 5]);
        assert_eq!(s.buffer_pools.alloc_mb_width, 4);
        assert_eq!(s.buffer_pools.alloc_mb_height, 3);
        assert_eq!(s.buffer_pools.alloc_mb_stride, 5);
        assert!(s.buffer_pools.qscale_table_pool.is_some());
        assert!(s.buffer_pools.mb_type_pool.is_some());
        assert!(s.buffer_pools.motion_val_pool.is_none());
        // mb_array_size = mb_height * mb_stride = 15 (mb_num is 12)
        assert!(s.mbskip_table.len() == 17);
        assert!(s.mbintra_table.len() == 15);
        assert!(s.dc_val_base.len() == 103);
        assert!(s.dc_val_base.iter().all(|&v| v == 1024));
        assert_eq!(s.dc_val, 10);
        assert_eq!(s.mb_index2xy, vec![0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14]);
        assert!(s.er.error_status_table.len() == 15);
        assert!(s.er.er_temp_buffer.len() == 15 * 17);
        assert_eq!(s.er.dc_val.off, [10, 10 + 9 * 2 * 3 + 5, 10 + 9 * 2 * 3 + 5 + 5 * 4]);
    }

    #[test]
    fn ff_mpv_init_context_frame_mpeg2_interlaced() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.codec_id = AV_CODEC_ID_MPEG2VIDEO;
        s.encoding = 0;
        s.progressive_sequence = 0;
        assert_eq!(ff_mpv_init_context_frame(&mut s), 0);
        assert_eq!(s.mb_height, 4); // (48 + 31) / 32 * 2
        assert_eq!(s.v_edge_pos, 64);
    }

    #[test]
    fn ff_mpv_init_context_frame_mpeg4() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.codec_id = AV_CODEC_ID_MPEG4;
        s.encoding = 0;
        s.out_format = OutputFormat::FmtH263;
        s.h263_pred = 0;
        assert_eq!(ff_mpv_init_context_frame(&mut s), 0);
        assert!(s.buffer_pools.mbskip_table_pool.is_some());
        assert!(s.buffer_pools.motion_val_pool.is_some());
        assert!(s.buffer_pools.ref_index_pool.is_some());
        assert!(!s.cbp_table.is_empty());
        assert!(!s.pred_dir_table.is_empty());
        assert!(!s.ac_val_base.is_empty());
        assert_eq!(s.ac_val, 10);
        // p_field_mv_table offsets: mb_stride+1, then +mv_table_size
        assert_eq!(s.p_field_mv_table, [[6, 32], [58, 84]]);
        assert_eq!(s.p_field_mv_table_base.len(), 26 * 4);
    }

    #[test]
    fn ff_mpv_init_context_frame_vc1_aligns() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.codec_id = AV_CODEC_ID_MPEG2VIDEO;
        s.encoding = 0;
        s.progressive_sequence = 1;
        s.msmpeg4_version = MSMP4_VC1;
        assert_eq!(ff_mpv_init_context_frame(&mut s), 0);
        assert_eq!(s.mb_height, 3);
        assert_eq!(s.buffer_pools.alloc_mb_height, 4); // FFALIGN(3, 2)
        assert_eq!(s.dc_val_base.len(), 131);
    }

    #[test]
    fn ff_mpv_init_context_frame_encoding_slices() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.codec_id = AV_CODEC_ID_MPEG4;
        s.encoding = 1;
        s.out_format = OutputFormat::FmtH263;
        s.avctx.borrow_mut().set_option_int("slices", 4);
        assert_eq!(ff_mpv_init_context_frame(&mut s), 0);
        // nb_slices = 4 reduced to mb_height = 3
        assert_eq!(s.slice_context_count, 3);
        // encoding: no dc_val/ac_val unless h263_pred/aic
        assert!(s.dc_val_base.is_empty());
        assert!(s.ac_val_base.is_empty());
    }

    #[test]
    fn ff_mpv_init_context_frame_too_many_threads() {
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        s.codec_id = AV_CODEC_ID_MPEG4;
        s.encoding = 0;
        s.avctx.borrow_mut().set_option_int("threads", 64);
        // active_thread_type is always 0 in this port -> nb_slices stays 1
        assert_eq!(ff_mpv_init_context_frame(&mut s), 0);
        assert_eq!(s.slice_context_count, 1);
    }

    #[test]
    fn ff_mpv_common_defaults_test() {
        let mut s = MpegEncContext::default();
        s.slice_context_count = 7;
        ff_mpv_common_defaults(&mut s);
        assert_eq!(s.chroma_qscale_table, &DEFAULT_CHROMA_QSCALE_TABLE);
        assert_eq!(s.progressive_frame, 1);
        assert_eq!(s.progressive_sequence, 1);
        assert_eq!(s.picture_structure, PICT_FRAME);
        assert_eq!(s.slice_context_count, 1);
    }

    #[test]
    fn ff_init_scantable_identity() {
        let mut st = ScanTable::default();
        let mut perm = [0u8; 64];
        for (i, p) in perm.iter_mut().enumerate() {
            *p = i as u8;
        }
        ff_init_scantable(&perm, &mut st, &FF_ZIGZAG_DIRECT);
        assert_eq!(st.permutated, FF_ZIGZAG_DIRECT);
        assert_eq!(st.scantable, Some(&FF_ZIGZAG_DIRECT));
        // raster_end is the running max
        let mut end = -1i32;
        for i in 0..64 {
            end = end.max(FF_ZIGZAG_DIRECT[i] as i32);
            assert_eq!(st.raster_end[i], end as u8);
        }
    }

    #[test]
    fn ff_mpv_idct_init_scantables() {
        let mut s = ctx();
        s.codec_id = AV_CODEC_ID_MPEG4;
        s.studio_profile = 1;
        s.alternate_scan = 0;
        ff_mpv_idct_init(&mut s);
        assert!(s.idsp.mpeg4_studio_profile);
        assert_eq!(s.intra_scantable.permutated, FF_ZIGZAG_DIRECT);
        assert_eq!(s.inter_scantable.permutated, FF_ZIGZAG_DIRECT);
        s.alternate_scan = 1;
        ff_mpv_idct_init(&mut s);
        assert_eq!(s.intra_scantable.permutated, ALTERNATE_VERTICAL_SCAN);
        assert_eq!(s.inter_scantable.permutated, ALTERNATE_VERTICAL_SCAN);
        // sticky: non-MPEG4 codecs never clear the flag
        s.codec_id = AV_CODEC_ID_MPEG2VIDEO;
        ff_mpv_idct_init(&mut s);
        assert!(s.idsp.mpeg4_studio_profile);
    }

    #[test]
    fn ff_mpv_init_duplicate_contexts_boundaries() {
        let mut s = ctx();
        s.mb_height = 3;
        s.slice_context_count = 2;
        s.slice_ctx_size = 0;
        assert_eq!(ff_mpv_init_duplicate_contexts(&mut s), 0);
        assert_eq!(s.start_mb_y, 0);
        assert_eq!(s.end_mb_y, 2);
        {
            let c = s.thread_context[1].as_ref().unwrap().borrow();
            assert_eq!((c.start_mb_y, c.end_mb_y), (2, 3));
        }
        let mut s = ctx();
        s.mb_height = 3;
        s.slice_context_count = 3;
        assert_eq!(ff_mpv_init_duplicate_contexts(&mut s), 0);
        assert_eq!(s.end_mb_y, 1);
        {
            let c1 = s.thread_context[1].as_ref().unwrap().borrow();
            let c2 = s.thread_context[2].as_ref().unwrap().borrow();
            assert_eq!((c1.start_mb_y, c1.end_mb_y), (1, 2));
            assert_eq!((c2.start_mb_y, c2.end_mb_y), (2, 3));
        }
        let mut s = ctx();
        s.mb_height = 5;
        s.slice_context_count = 2;
        assert_eq!(ff_mpv_init_duplicate_contexts(&mut s), 0);
        assert_eq!(s.end_mb_y, 3);
        {
            let c = s.thread_context[1].as_ref().unwrap().borrow();
            assert_eq!((c.start_mb_y, c.end_mb_y), (3, 5));
        }
    }

    #[test]
    fn ff_update_duplicate_context_restores() {
        let mut src = ctx();
        src.width = 64;
        src.height = 48;
        src.linesize = 64;
        src.uvlinesize = 32;
        src.mb_width = 4;
        src.mb_height = 3;
        src.mb_stride = 5;
        src.b8_stride = 9;
        src.start_mb_y = 11;
        src.end_mb_y = 22;
        src.dc_val_base = vec![0i16; 256];
        src.dc_val = 10;
        src.ac_val_base = vec![[0i16; 16]; 256];
        src.ac_val = 10;
        let mut dst = ctx();
        dst.dc_val_base = vec![0i16; 256];
        dst.dc_val = 20;
        dst.ac_val_base = vec![[0i16; 16]; 256];
        dst.ac_val = 20;
        dst.start_mb_y = 1;
        dst.end_mb_y = 2;
        assert_eq!(ff_update_duplicate_context(&mut dst, &src), 0);
        assert_eq!(dst.start_mb_y, 1);
        assert_eq!(dst.end_mb_y, 2);
        assert_eq!(dst.dc_val, 20);
        assert_eq!(dst.ac_val, 20);
        assert_eq!(dst.mb_width, 4);
        assert_eq!(dst.linesize, 64);
        assert_eq!(dst.sc.linesize, 64);
        assert!(dst.sc.edge_emu_buffer.is_some());
        assert!(dst.sc.scratchpad_buf.is_some());
        assert_eq!(dst.sc.obmc_scratchpad, Some(16));
        // larger linesize -> realloc
        src.linesize = 128;
        assert_eq!(ff_update_duplicate_context(&mut dst, &src), 0);
        assert_eq!(dst.sc.linesize, 128);
        // too small -> AVERROR_PATCHWELCOME
        src.linesize = 8;
        dst.sc.linesize = 0;
        assert_eq!(ff_update_duplicate_context(&mut dst, &src), AVERROR_PATCHWELCOME);
    }

    #[test]
    fn ff_mpv_framesize_alloc_edges() {
        let avctx = avcodec_alloc_context3(None);
        let mut sc = ScratchpadContext::default();
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 0), 0);
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 8), AVERROR_PATCHWELCOME);
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 24), 0);
        assert_eq!(sc.linesize, 24);
        assert!(sc.edge_emu_buffer.is_some());
        assert!(sc.scratchpad_buf.is_some());
        assert_eq!(sc.obmc_scratchpad, Some(16));
        // same linesize: early return
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 24), 0);
        // smaller linesize: early return
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 16), 0);
        assert_eq!(sc.linesize, 24);
        // larger linesize: realloc
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 100), 0);
        assert_eq!(sc.linesize, 100);
        // negative linesize
        assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, -100), 0);
        assert_eq!(sc.linesize, 100);
    }

    #[test]
    fn ff_mpv_common_init_end_to_end() {
        // pix_fmt NONE -> EINVAL
        let mut s = MpegEncContext::default();
        assert_eq!(ff_mpv_common_init(&mut s), averror(EINVAL));
        // zero dimensions + valid pix_fmt -> OK
        let mut s = ctx();
        assert_eq!(ff_mpv_common_init(&mut s), 0);
        assert_eq!(s.context_initialized, 1);
        assert_eq!((s.chroma_x_shift, s.chroma_y_shift), (1, 1));
        assert_eq!(s.slice_context_count, 1);
        assert_eq!(s.start_mb_y, 0);
        assert_eq!(s.end_mb_y, 0);
        ff_mpv_common_end(&mut s);
        assert_eq!(s.context_initialized, 0);
        assert_eq!(s.slice_context_count, 1);
        // 64x48 decoder
        let mut s = ctx();
        s.width = 64;
        s.height = 48;
        assert_eq!(ff_mpv_common_init(&mut s), 0);
        assert_eq!((s.mb_width, s.mb_height), (4, 3));
        assert_eq!((s.start_mb_y, s.end_mb_y), (0, 3));
        ff_mpv_common_end(&mut s);
        // invalid dimensions -> EINVAL
        let mut s = ctx();
        s.width = i32::MAX;
        s.height = i32::MAX;
        assert_eq!(ff_mpv_common_init(&mut s), averror(EINVAL));
    }

    #[test]
    fn gray_kernels() {
        let mut buf = vec![0u8; 64];
        gray16(&mut buf, &[], 16, 4);
        assert!(buf.iter().all(|&b| b == 128));
        let mut buf = vec![0u8; 64];
        gray16(&mut buf, &[], 32, 2);
        assert_eq!(&buf[..16], &[128u8; 16]);
        assert_eq!(&buf[32..48], &[128u8; 16]);
        assert_eq!(&buf[16..32], &[0u8; 16]);
        let mut buf = vec![0u8; 64];
        gray8(&mut buf, &[], 16, 4);
        assert_eq!(&buf[..8], &[128u8; 8]);
        assert_eq!(&buf[16..24], &[128u8; 8]);
        assert_eq!(&buf[8..16], &[0u8; 8]);
        // h <= 0: no writes
        let mut buf = vec![0u8; 64];
        gray16(&mut buf, &[], 16, 0);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn dsp_init_nomc() {
        let mut s = ctx();
        s.avctx.borrow_mut().set_option_int("debug", FF_DEBUG_NOMC);
        assert_eq!(ff_mpv_common_init(&mut s), 0);
        for i in 0..4 {
            assert!(s.hdsp.put_pixels_tab[0][i] as usize == gray16 as usize);
            assert!(s.hdsp.avg_pixels_tab[0][i] as usize == gray16 as usize);
            assert!(s.hdsp.put_no_rnd_pixels_tab[0][i] == Some(gray16));
            assert!(s.hdsp.put_pixels_tab[1][i] as usize == gray8 as usize);
            assert!(s.hdsp.avg_pixels_tab[1][i] as usize == gray8 as usize);
            assert!(s.hdsp.put_no_rnd_pixels_tab[1][i] == Some(gray8));
        }
        ff_mpv_common_end(&mut s);
    }

    #[test]
    fn codec_id_constants() {
        assert_eq!(AV_CODEC_ID_MPEG1VIDEO, 1);
        assert_eq!(AV_CODEC_ID_MPEG2VIDEO, 2);
        assert_eq!(AV_CODEC_ID_H263, 4);
        assert_eq!(AV_CODEC_ID_MPEG4, 12);
    }
}
