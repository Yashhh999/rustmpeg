//! Common MPEG video decoding code — port of `libavcodec/mpegvideo_dec.c`
//! (FFmpeg release/9.1).
//!
//! This module is the shared reconstruction engine for the MPEG-1/2, H.261,
//! H.263, MPEG-4 Part 2, MSMPEG4, WMV1/2/3 and VC-1 decoder families.  It is
//! a literal port of `mpegvideo_dec.c` plus the local equivalents of the
//! cross-file helpers that file calls.  Every function keeps the upstream
//! name (with the `ff_` prefix) and the upstream integer arithmetic so the
//! output is bit-exact with the C reference.
//!
//! # Upstream files mirrored here
//!
//! | upstream file | contents |
//! |---|---|
//! | `libavcodec/mpegvideo_dec.c` | the whole file (primary target) |
//! | `libavcodec/mpegpicture.h` / `.c` | `MPVPicture`, `MPVWorkPicture`, `ScratchpadContext`, `BufferPoolContext`, picture pool, `ff_mpv_unref_picture`, `ff_mpv_workpic_from_pic`, `ff_mpv_replace_picture`, `ff_mpv_pic_check_linesize`, `ff_mpv_alloc_pic_accessories`, `ff_mpv_framesize_alloc` |
//! | `libavcodec/mpegvideo.h` / `.c` | `MpegEncContext` (`MPVContext`), `ScanTable`, `OutputFormat`, `ff_mpv_common_defaults`, `ff_mpv_idct_init`, `ff_mpv_init_context_frame`, `ff_mpv_free_context_frame`, `ff_mpv_init_duplicate_contexts`, `ff_mpv_common_end`, `ff_init_block_index`, `ff_set_qscale` |
//! | `libavcodec/mpegvideo_unquantize.c` | `ff_init_scantable` (only the scantable helper; the unquantizers themselves stay pluggable — see below) |
//! | `libavcodec/mpegvideo_motion.c` | `ff_mpv_motion` and its static callees (hpel / qpel / OBMC / field / DMV motion) |
//! | `libavcodec/mpegutils.c` | `ff_draw_horiz_band`, `ff_print_debug_info2` |
//! | `libavcodec/h261.c` | `ff_h261_loop_filter` |
//! | `libavcodec/h263.h` | `ff_h263_round_chroma` |
//! | `libavcodec/wmv2dec.c` | `ff_mspel_motion`, `ff_wmv2_add_mb` (mspel kernels) |
//! | `libavcodec/mpeg4videodec.c` | `ff_mpeg4_mcsel_motion`, `ff_mpeg4_decode_studio` |
//! | `libavcodec/mpeg4videodsp.c` | `gmc1_c`, `ff_gmc_c` |
//! | `libavcodec/thread.h`, `threadprogress.c`, `pthread_frame.c` | `ThreadProgress`, `ff_thread_progress_*`, `ff_thread_can_start_frame`, `ff_thread_get_buffer`, `ff_thread_sync_ref` (single-threaded model) |
//! | `libavcodec/hwaccel.c` | `ff_hwaccel_frame_priv_alloc` (no-op) |
//!
//! # Rust adaptations (documented deviations)
//!
//! * The crate is `#![forbid(unsafe_code)]`, so all C pointer arithmetic is
//!   expressed with byte offsets (`usize`) into plane buffers plus safe
//!   slices.  Plane buffers are the `AVFrame` allocations from
//!   `rustmpeg_util::av_frame_get_buffer` (single allocation, per-plane
//!   `data_offset`), with the same edge borders FFmpeg uses.
//! * `AVCodecContext *` becomes `Rc<RefCell<AVCodecContext>>` stored on the
//!   context (`MpegEncContext::avctx`), because C reaches the context through
//!   `s->avctx` from many functions and the local `AVCodecContext` is not
//!   `Clone`.  `ff_mpv_decode_close` / `ff_mpeg_update_thread_context` /
//!   `ff_mpeg_flush` take the context(s) directly instead of reading
//!   `avctx->priv_data` (which the local model does not have).
//! * Pictures are `Rc<RefCell<MPVPicture>>` (C uses an `AVRefStructPool` of
//!   `MPVPicture`).  The pool is modeled by [`PicturePool`]; entries are
//!   freshly allocated (recycling has no observable effect because every
//!   picture is fully re-initialised on allocation).
//! * `dct_unquantize_intra` / `dct_unquantize_inter` are function-pointer
//!   fields exactly like C; the concrete unquantizers live in
//!   `mpegvideo_unquantize.c` and are installed by the codec decoder.
//! * `avctx->draw_horiz_band` is not modeled on `AVCodecContext`; the
//!   callback is carried on [`MpegEncContext::draw_horiz_band`] instead.
//! * Frame threading (`FF_THREAD_FRAME`) is not modeled: `ff_thread_*`
//!   helpers are the single-threaded fallbacks (`ff_thread_can_start_frame`
//!   returns 1, `ff_thread_sync_ref` returns `FF_THREAD_NO_FRAME_THREADING`,
//!   progress reporting is a no-op counter).
//! * `CONFIG_GRAY` is always true (the build has no gray-only configuration
//!   distinction), so the `!CONFIG_GRAY || !(flags & AV_CODEC_FLAG_GRAY)`
//!   guards keep their C meaning with `CONFIG_GRAY = 1`.
//! * `CONFIG_SMALL = 0`, `CONFIG_WMV2_DECODER = 1`, `CONFIG_MPEG4_DECODER = 1`,
//!   `CONFIG_H261_DECODER = 1`, `HAVE_THREADS = 0` (the C `#if` branches are
//!   resolved accordingly).
//!
//! # Traps
//!
//! * `ff_h263_round_chroma` uses the 16-entry `h263_chroma_roundtab` plus
//!   `x >> 3` (arithmetic shift, so negative `x` rounds toward -inf then
//!   biases) — not `(x + 1) >> 1`.
//! * The lowres motion paths index `pix_op[lowres - 1]` / `pix_op[op_index]`
//!   with `op_index = lowres - 1 + chroma_x_shift`; `av_assert2(op_index <= 3)`
//!   is kept as `debug_assert!`.
//! * `mpeg_motion_lowres` / `hpel_motion_lowres` replicate the C
//!   `(unsigned)src_x > FFMAX(...)` edge tests with wrapping `u32` casts;
//!   the `emulated_edge_mc` calls pass the *picture origin* slice (not the
//!   advanced block pointer) because the safe-Rust `emulated_edge_mc_8`
//!   takes coordinates relative to the picture origin.
//! * `ff_mpv_reconstruct_mb` writes `cur_pic.qscale_table[mb_xy]` and
//!   `mbskip_table[mb_xy]` *before* the intra/inter branch, exactly like C.
//! * `put_dct` / `add_dequant_dct` call the unquantizer with `&mut block[i]`
//!   and then the IDCT; the IDCT is `idsp.idct_put` / `idsp.idct_add`
//!   (function pointers copied out before the mutable plane borrow).
//!
//! # Documented limits
//!
//! * Hardware accelerators (`ff_hwaccel_frame_priv_alloc`) are a no-op.
//! * Slice / frame threading is single-threaded (see above).
//! * The `AVRefStructPool` picture recycling is not modeled (fresh pictures).
//! * `ff_mpv_init_context_frame` allocates the decoder-relevant tables; the
//!   encoder-only fields (`p_field_mv_table`, `coded_block`) are allocated
//!   but unused by the decoder paths.

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_codec_core::avcodec::{
    av_image_check_size2, AVCodecContext, AV_CODEC_EXPORT_DATA_MVS,
    AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS,
};
use rustmpeg_codec_core::blockdsp::{ff_blockdsp_init, BlockDSPContext};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_FLV1, AV_CODEC_ID_H261, AV_CODEC_ID_H263, AV_CODEC_ID_H264,
    AV_CODEC_ID_MSS2, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4,
    AV_CODEC_ID_NONE, AV_CODEC_ID_VC1IMAGE, AV_CODEC_ID_WMV2, AV_CODEC_ID_WMV3IMAGE,
};
use rustmpeg_codec_core::decode::{ff_get_buffer, avcodec_default_get_buffer2};
use rustmpeg_codec_core::h264chroma::{ff_h264chroma_init, H264ChromaContext, H264ChromaMcFunc};
use rustmpeg_codec_core::hpeldsp::{ff_hpeldsp_init, HpelDSPContext, OpPixelsFunc};
use rustmpeg_codec_core::idctdsp::{ff_idctdsp_init, IDCTDSPContext};
use rustmpeg_codec_core::mpegutils::{PICT_BOTTOM_FIELD, PICT_FRAME};
use rustmpeg_codec_core::qpeldsp::{QpelDSPContext, QpelMcFunc};
use rustmpeg_codec_core::videodsp::{ff_videodsp_init, VideoDSPContext};
use rustmpeg_util::av_log;
use rustmpeg_util::frame::picture_type::{I as AV_PICTURE_TYPE_I, B as AV_PICTURE_TYPE_B};
use rustmpeg_util::frame::{av_frame_unref, AVBuffer, AVFrame, AV_NUM_DATA_POINTERS};
use rustmpeg_util::frame_flag::{INTERLACED as AV_FRAME_FLAG_INTERLACED, KEY as AV_FRAME_FLAG_KEY, TOP_FIELD_FIRST as AV_FRAME_FLAG_TOP_FIELD_FIRST};
use rustmpeg_util::imgutils::av_pix_fmt_count_planes;
use rustmpeg_util::log::{AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::video_enc_params::{
    av_set_video_enc_params_block, av_video_enc_params_block, av_video_enc_params_create_side_data,
    AVVideoBlockParams, video_enc_params_type,
};
use rustmpeg_util::{AVERROR_PATCHWELCOME, AVERROR_BUG};

/// `FF_MPV_QSCALE_TYPE_MPEG1` / `FF_MPV_QSCALE_TYPE_MPEG2` (mpegvideodec.h).
pub const FF_MPV_QSCALE_TYPE_MPEG1: i32 = 0;
pub const FF_MPV_QSCALE_TYPE_MPEG2: i32 = 1;

/// `enum OutputFormat` (mpegvideo.h).
pub const FMT_MPEG1: i32 = 0;
pub const FMT_H261: i32 = 1;
pub const FMT_H263: i32 = 2;
pub const FMT_MJPEG: i32 = 3;
pub const FMT_SPEEDHQ: i32 = 4;

/// `MV_DIR_FORWARD` / `MV_DIR_BACKWARD` / `MV_DIRECT` (mpegvideo.h).
pub const MV_DIR_FORWARD: i32 = 1;
pub const MV_DIR_BACKWARD: i32 = 2;
pub const MV_DIRECT: i32 = 4;

/// `MV_TYPE_*` (mpegvideo.h).
pub const MV_TYPE_16X16: i32 = 0;
pub const MV_TYPE_8X8: i32 = 1;
pub const MV_TYPE_16X8: i32 = 2;
pub const MV_TYPE_FIELD: i32 = 3;
pub const MV_TYPE_DMV: i32 = 4;

/// `CHROMA_420` / `CHROMA_422` / `CHROMA_444` (mpegvideo.h).
pub const CHROMA_420: i32 = 1;
pub const CHROMA_422: i32 = 2;
pub const CHROMA_444: i32 = 3;

/// `NOT_MPEG12_H261` / `MAY_BE_MPEG12_H261` / `DEFINITELY_MPEG12_H261`.
pub const NOT_MPEG12_H261: i32 = 0;
pub const MAY_BE_MPEG12_H261: i32 = 1;
pub const DEFINITELY_MPEG12_H261: i32 = 2;

/// `FF_BUG_HPEL_CHROMA` / `FF_BUG_QPEL_CHROMA` / `FF_BUG_QPEL_CHROMA2` /
/// `FF_BUG_IEDGE` (avcodec.h).
pub const FF_BUG_QPEL_CHROMA: i32 = 64;
pub const FF_BUG_QPEL_CHROMA2: i32 = 256;
pub const FF_BUG_HPEL_CHROMA: i32 = 2048;
pub const FF_BUG_IEDGE: i32 = 32768;

/// `FF_DEBUG_MB_TYPE` / `FF_DEBUG_QP` / `FF_DEBUG_DCT_COEFF` / `FF_DEBUG_NOMC`.
pub const FF_DEBUG_MB_TYPE: i64 = 8;
pub const FF_DEBUG_QP: i64 = 16;
pub const FF_DEBUG_DCT_COEFF: i64 = 0x40;
pub const FF_DEBUG_NOMC: i64 = 0x0100_0000;

/// `AV_GET_BUFFER_FLAG_REF` (avcodec.h).
pub const AV_GET_BUFFER_FLAG_REF: i32 = 1 << 0;

/// `SLICE_FLAG_CODED_ORDER` / `SLICE_FLAG_ALLOW_FIELD` (avcodec.h).
pub const SLICE_FLAG_CODED_ORDER: i32 = 0x0001;
pub const SLICE_FLAG_ALLOW_FIELD: i32 = 0x0002;

/// `AVDISCARD_NONREF` / `AVDISCARD_NONKEY` / `AVDISCARD_ALL` (avcodec.h).
pub const AVDISCARD_NONREF: i64 = 8;
pub const AVDISCARD_NONKEY: i64 = 32;
pub const AVDISCARD_ALL: i64 = 48;

/// `AV_CODEC_FLAG_GRAY` (avcodec.h).
pub const AV_CODEC_FLAG_GRAY: i64 = 1 << 13;

/// `AV_CODEC_FLAG_INTERLACED_ME` (avcodec.h).
pub const AV_CODEC_FLAG_INTERLACED_ME: i64 = 1 << 29;

/// `enum ThreadingStatus` (thread.h).  Note the C enum order: IS_COPY = 0,
/// IS_FIRST_THREAD = 1, NO_FRAME_THREADING = 2.
pub const FF_THREAD_IS_COPY: i32 = 0;
pub const FF_THREAD_IS_FIRST_THREAD: i32 = 1;
pub const FF_THREAD_NO_FRAME_THREADING: i32 = 2;

/// `FF_THREAD_FRAME` / `FF_THREAD_SLICE` (avcodec.h).
pub const FF_THREAD_FRAME: i64 = 1;
pub const FF_THREAD_SLICE: i64 = 2;

/// `MAX_THREADS` (mpegvideo.h).
pub const MAX_THREADS: usize = 32;

/// `MPV_MAX_PLANES` (mpegpicture.h).
pub const MPV_MAX_PLANES: usize = 3;

/// `EDGE_WIDTH` (mpegpicture.h).
pub const EDGE_WIDTH: usize = 16;

/// `INT_MAX` sentinel used by `ff_thread_progress_report`.
const INT_MAX: i32 = i32::MAX;

/// `CONFIG_SMALL` is 0 in a full build.
const CONFIG_SMALL: bool = false;
/// `CONFIG_GRAY` is 1 (the guards keep their C meaning).
const CONFIG_GRAY: bool = true;
/// `CONFIG_WMV2_DECODER` / `CONFIG_MPEG4_DECODER` / `CONFIG_H261_DECODER`.
const CONFIG_WMV2_DECODER: bool = true;
const CONFIG_MPEG4_DECODER: bool = true;
const CONFIG_H261_DECODER: bool = true;
/// `HAVE_THREADS` is 0 in the single-threaded model.
const HAVE_THREADS: bool = false;

// ============================================================================
// Small helpers
// ============================================================================

/// `ff_toupper4()` (`libavcodec/internal.h`, defined in `utils.c`): uppercase
/// each of the four bytes of a FOURCC tag.
#[must_use]
pub const fn ff_toupper4(x: u32) -> u32 {
    let mut r = x;
    let mut i = 0;
    while i < 4 {
        let b = (r >> (i * 8)) & 0xff;
        let up = if (b as u8).is_ascii_lowercase() { b - 32 } else { b };
        r = (r & !(0xff << (i * 8))) | (up << (i * 8));
        i += 1;
    }
    r
}

/// `ff_h263_round_chroma()` (`h263.h`): the 16-entry rounding table plus
/// `x >> 3` (arithmetic shift).
#[must_use]
pub const fn ff_h263_round_chroma(x: i32) -> i32 {
    const H263_CHROMA_ROUNDTAB: [i32; 16] = [
        0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1,
    ];
    H263_CHROMA_ROUNDTAB[(x & 0xf) as usize] + (x >> 3)
}

/// `av_pix_fmt_get_chroma_sub_sample()` (`libavutil/pixdesc.c`).
/// Returns `AVERROR(ENOSYS)` (-38) for an unknown format.
#[must_use]
pub fn av_pix_fmt_get_chroma_sub_sample(pix_fmt: i32) -> Result<(i32, i32), i32> {
    match rustmpeg_util::av_pix_fmt_desc_get(pix_fmt) {
        Some(desc) => Ok((desc.log2_chroma_w, desc.log2_chroma_h)),
        None => Err(-38),
    }
}

/// `av_image_check_size()` (`libavutil/imgutils.c`, `AV_PIX_FMT_NONE` path).
#[must_use]
pub fn av_image_check_size(w: u32, h: u32) -> i32 {
    av_image_check_size2(w, h, i64::MAX, AV_PIX_FMT_NONE)
}

/// `FFALIGN(x, a)` for non-negative `a`.
#[must_use]
pub const fn ffalign(x: i32, a: i32) -> i32 {
    if a <= 0 {
        x
    } else {
        (x + a - 1) / a * a
    }
}

/// `AV_CEIL_RSHIFT(a, b)` for non-negative `a`.
#[must_use]
pub const fn av_ceil_rshift(a: i32, b: i32) -> i32 {
    if b <= 0 {
        a
    } else if b >= 31 {
        0
    } else {
        ((a as u32).wrapping_add((1u32 << b) - 1) >> b) as i32
    }
}

/// `FFMAX` / `FFMIN` for i32.
#[must_use]
pub const fn ffmax(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}
#[must_use]
pub const fn ffmin(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

/// `emms_c()` — no-op on the pure-Rust build (no MMX state to clear).
#[inline]
pub fn emms_c() {}

// ============================================================================
// ScanTable / OutputFormat (mpegvideo.h)
// ============================================================================

/// `ScanTable` (mpegvideo.h).
#[derive(Clone, Copy)]
pub struct ScanTable {
    pub scantable: Option<&'static [u8; 64]>,
    pub permutated: [u8; 64],
    pub raster_end: [u8; 64],
}

impl Default for ScanTable {
    fn default() -> Self {
        Self {
            scantable: None,
            permutated: [0; 64],
            raster_end: [0; 64],
        }
    }
}

/// `ff_init_scantable()` (`libavcodec/mpegvideo_unquantize.c`).
pub fn ff_init_scantable(permutation: &[u8; 64], st: &mut ScanTable, src_scantable: &'static [u8; 64]) {
    st.scantable = Some(src_scantable);
    let mut end: i32 = -1;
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
// DSP context types not (yet) in rustmpeg-codec-core
// ============================================================================

/// `gmc1` callback (`mpeg4videodsp.h`).
pub type Gmc1Fn = fn(&mut [u8], &[u8], isize, i32, i32, i32, i32);
/// `gmc` callback (`mpeg4videodsp.h`): `fn(dst, src, stride, h, ox, oy, dxx,
/// dxy, dyx, dyy, shift, r, width, height)`.
pub type GmcFn = fn(
    &mut [u8],
    &[u8],
    isize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
);

/// `Mpeg4VideoDSPContext` (`mpeg4videodsp.h`).
#[derive(Clone, Copy)]
pub struct Mpeg4VideoDSPContext {
    pub gmc1: Gmc1Fn,
    pub gmc: GmcFn,
}

impl Default for Mpeg4VideoDSPContext {
    fn default() -> Self {
        Self {
            gmc1: gmc1_c,
            gmc: ff_gmc_c,
        }
    }
}

/// `ff_mpeg4videodsp_init()` (C reference only).
pub fn ff_mpeg4videodsp_init(c: &mut Mpeg4VideoDSPContext) {
    c.gmc1 = gmc1_c;
    c.gmc = ff_gmc_c;
}

/// `dct_unquantize_intra` / `dct_unquantize_inter` callback type
/// (`mpegvideo.h`): `void (*)(const MPVContext *s, int16_t *block, int n, int qscale)`.
pub type DctUnquantizeFn = fn(&MpegEncContext, &mut [i16; 64], i32, i32);

/// WMV2 mspel kernel type.  C: `qpel_mc_func` = `void (*)(uint8_t *dst,
/// const uint8_t *src, ptrdiff_t stride)`, but the kernels read `src[-1]` /
/// `src[-stride]` inside the edge border, so the safe-Rust form takes the full
/// plane plus byte offsets: `fn(dst, dst_off, dst_stride, src, src_off, src_stride)`.
type MspelFn = fn(&mut [u8], usize, usize, &[u8], usize, usize);

/// `avctx->draw_horiz_band` callback (carried on `MpegEncContext` because the
/// local `AVCodecContext` does not model the field).
pub type DrawHorizBandFn = fn(
    &AVCodecContext,
    &AVFrame,
    &[i32; AV_NUM_DATA_POINTERS],
    i32,
    i32,
    i32,
);

// ============================================================================
// ThreadProgress / thread stubs (threadprogress.c, pthread_frame.c)
// ============================================================================

/// `ThreadProgress` (threadprogress.h).  Single-threaded model: the counter
/// is a plain `Cell`-like `i32`; `report`/`await` never block.
#[derive(Clone, Copy, Default)]
pub struct ThreadProgress {
    pub progress: i32,
    pub init: u32,
}

/// `ff_thread_progress_init()`.
pub fn ff_thread_progress_init(pro: &mut ThreadProgress, init_mode: i32) -> i32 {
    pro.progress = if init_mode != 0 { -1 } else { INT_MAX };
    pro.init = init_mode as u32;
    0
}

/// `ff_thread_progress_destroy()`.
pub fn ff_thread_progress_destroy(pro: &mut ThreadProgress) {
    pro.init = 0;
}

/// `ff_thread_progress_reset()` (static inline in C).
pub fn ff_thread_progress_reset(pro: &mut ThreadProgress) {
    pro.progress = if pro.init != 0 { -1 } else { INT_MAX };
}

/// `ff_thread_progress_report()`.
pub fn ff_thread_progress_report(pro: &mut ThreadProgress, n: i32) {
    if pro.progress >= n {
        return;
    }
    pro.progress = n;
}

/// `ff_thread_progress_await()`.
pub fn ff_thread_progress_await(pro: &ThreadProgress, n: i32) {
    let _ = (pro, n);
}

/// `ff_thread_can_start_frame()` — single-threaded fallback returns 1.
#[must_use]
pub fn ff_thread_can_start_frame(_avctx: &AVCodecContext) -> i32 {
    1
}

/// `ff_thread_sync_ref()` — single-threaded fallback.
#[must_use]
pub fn ff_thread_sync_ref(_avctx: &AVCodecContext, _offset: usize) -> i32 {
    FF_THREAD_NO_FRAME_THREADING
}

/// `ff_thread_get_buffer()` — single-threaded fallback: `ff_get_buffer()`.
pub fn ff_thread_get_buffer(avctx: &mut AVCodecContext, f: &mut AVFrame, flags: i32) -> i32 {
    match ff_get_buffer(avctx, f, flags) {
        Ok(()) => 0,
        Err(e) => {
            av_log(Some(&avctx.opts), AV_LOG_ERROR, "thread_get_buffer() failed\n");
            e
        }
    }
}

/// `ff_hwaccel_frame_priv_alloc()` — no hardware acceleration: no-op.
#[must_use]
pub fn ff_hwaccel_frame_priv_alloc(_avctx: &AVCodecContext, _priv: &mut Option<AVBuffer>) -> i32 {
    0
}

// ============================================================================
// ScratchpadContext / BufferPoolContext (mpegpicture.h)
// ============================================================================

/// `ScratchpadContext` (mpegpicture.h).
#[derive(Default)]
pub struct ScratchpadContext {
    pub edge_emu_buffer: Vec<u8>,
    pub obmc_scratchpad: usize,
    pub scratchpad_buf: Vec<u8>,
    pub linesize: i32,
}

/// `BufferPoolContext` (mpegpicture.h).  The table pools are modeled by the
/// per-picture `Vec`s; the `alloc_mb_*` fields record the geometry the tables
/// were sized for (C asserts against them in `alloc_picture`).
#[derive(Default)]
pub struct BufferPoolContext {
    pub alloc_mb_width: i32,
    pub alloc_mb_height: i32,
    pub alloc_mb_stride: i32,
}

// ============================================================================
// MPVPicture / MPVWorkPicture (mpegpicture.h)
// ============================================================================

/// `MPVPicture` (mpegpicture.h).  The pixel data lives in `f` (an `AVFrame`
/// with the single-allocation video layout); the per-MB tables are `Vec`s
/// with the same `+ 2 * mb_stride + 1` border FFmpeg uses.
pub struct MPVPicture {
    pub f: AVFrame,
    pub qscale_table_base: Vec<i8>,
    /// Offset of `qscale_table` within `qscale_table_base` (`2 * mb_stride + 1`).
    pub qscale_table: usize,
    pub motion_val_base: [Vec<i16>; 2],
    /// Offset of `motion_val[i]` within `motion_val_base[i]` (4 elements).
    pub motion_val: [usize; 2],
    pub mb_type_base: Vec<u32>,
    pub mb_type: usize,
    pub mbskip_table: Vec<u8>,
    pub ref_index: [Vec<i8>; 2],
    pub hwaccel_picture_private: Option<AVBuffer>,
    pub mb_width: i32,
    pub mb_height: i32,
    pub mb_stride: i32,
    pub dummy: i32,
    pub field_picture: i32,
    pub b_frame_score: i32,
    pub reference: i32,
    pub shared: i32,
    pub display_picture_number: i32,
    pub coded_picture_number: i32,
    pub progress: ThreadProgress,
}

impl Default for MPVPicture {
    fn default() -> Self {
        Self {
            f: AVFrame::new(),
            qscale_table_base: Vec::new(),
            qscale_table: 0,
            motion_val_base: [Vec::new(), Vec::new()],
            motion_val: [0, 0],
            mb_type_base: Vec::new(),
            mb_type: 0,
            mbskip_table: Vec::new(),
            ref_index: [Vec::new(), Vec::new()],
            hwaccel_picture_private: None,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            dummy: 0,
            field_picture: 0,
            b_frame_score: 0,
            reference: 0,
            shared: 0,
            display_picture_number: 0,
            coded_picture_number: 0,
            progress: ThreadProgress::default(),
        }
    }
}

impl MPVPicture {
    /// `mpv_pic_reset()` (`mpegpicture.c`): release the frame and tables.
    fn reset(&mut self) {
        self.hwaccel_picture_private = None;
        av_frame_unref(&mut self.f);
        ff_thread_progress_reset(&mut self.progress);
        self.qscale_table_base.clear();
        self.motion_val_base = [Vec::new(), Vec::new()];
        self.mb_type_base.clear();
        self.mbskip_table.clear();
        self.ref_index = [Vec::new(), Vec::new()];
        self.mb_type = 0;
        self.qscale_table = 0;
        self.mb_stride = 0;
        self.mb_width = 0;
        self.mb_height = 0;
        self.dummy = 0;
        self.field_picture = 0;
        self.b_frame_score = 0;
        self.reference = 0;
        self.shared = 0;
        self.display_picture_number = 0;
        self.coded_picture_number = 0;
    }
}

/// A reference-counted picture (C: `AVRefStruct *ptr` in `MPVWorkPicture`).
pub type PicRef = Rc<RefCell<MPVPicture>>;

/// `MPVWorkPicture` (mpegpicture.h).  `data[i]` is the byte offset of plane
/// `i` within the picture's frame buffer (C: `uint8_t *data[3]`); `linesize`
/// mirrors `f->linesize`.
#[derive(Clone, Default)]
pub struct MPVWorkPicture {
    pub data: [usize; MPV_MAX_PLANES],
    pub linesize: [isize; MPV_MAX_PLANES],
    pub ptr: Option<PicRef>,
    pub reference: i32,
}

impl MPVWorkPicture {
    /// `set_workpic_from_pic()` (`mpegpicture.c`).
    fn set_from_pic(&mut self, pic: &MPVPicture) {
        for i in 0..MPV_MAX_PLANES {
            self.data[i] = pic.f.data_offset[i];
            self.linesize[i] = pic.f.linesize[i] as isize;
        }
        self.reference = pic.reference;
    }
}

/// `PicturePool` — models `ff_mpv_alloc_pic_pool()` / `av_refstruct_pool_get()`.
/// Entries are freshly allocated (see module docs).
pub struct PicturePool {
    _priv: (),
}

impl PicturePool {
    /// `ff_mpv_alloc_pic_pool(init_progress)`.
    #[must_use]
    pub fn new(_init_progress: i32) -> Self {
        Self { _priv: () }
    }

    /// `av_refstruct_pool_get()`.
    #[must_use]
    pub fn get(&self) -> Option<PicRef> {
        let mut pic = MPVPicture::default();
        ff_thread_progress_init(&mut pic.progress, 1);
        pic.f = AVFrame::new();
        Some(Rc::new(RefCell::new(pic)))
    }
}

// ============================================================================
// MpegEncContext (mpegvideo.h)
// ============================================================================

/// `MpegEncContext` (`MPVContext` in the decoder headers).  Only the fields
/// referenced by `mpegvideo_dec.c` and its local callees are present; the
/// decoder-specific fields (prediction tables, etc.) are allocated by
/// `ff_mpv_init_context_frame` where the C does.
pub struct MpegEncContext {
    pub avctx: Rc<RefCell<AVCodecContext>>,

    pub y_dc_scale: i32,
    pub c_dc_scale: i32,
    pub ac_pred: i32,
    pub block_last_index: [i32; 12],
    pub h263_aic: i32,

    pub inter_scantable: ScanTable,
    pub intra_scantable: ScanTable,

    pub width: i32,
    pub height: i32,
    pub out_format: i32,
    pub h263_pred: i32,

    pub codec_id: i32,
    pub encoding: i32,
    pub workaround_bugs: i32,
    pub codec_tag: u32,

    pub context_initialized: i32,
    pub mb_width: i32,
    pub mb_height: i32,
    pub mb_stride: i32,
    pub b8_stride: i32,
    pub h_edge_pos: i32,
    pub v_edge_pos: i32,
    pub mb_num: i32,
    pub linesize: isize,
    pub uvlinesize: isize,
    pub picture_pool: Option<Rc<PicturePool>>,
    pub buffer_pools: BufferPoolContext,

    pub start_mb_y: i32,
    pub end_mb_y: i32,
    pub slice_context_count: i32,

    pub last_pic: MPVWorkPicture,
    pub next_pic: MPVWorkPicture,
    pub cur_pic: MPVWorkPicture,

    pub dc_val_base: Vec<i16>,
    pub dc_val: usize,
    pub y_dc_scale_table: Vec<u8>,
    pub c_dc_scale_table: Vec<u8>,
    pub chroma_qscale_table: Vec<u8>,
    pub coded_block_base: Vec<u8>,
    pub coded_block: usize,
    pub ac_val_base: Vec<i16>,
    pub ac_val: usize,
    pub mb_skipped: i32,
    pub mbskip_table: Vec<u8>,
    pub mbintra_table: Vec<u8>,
    pub cbp_table: Vec<u8>,
    pub pred_dir_table: Vec<u8>,

    pub sc: ScratchpadContext,

    pub qscale: i32,
    pub chroma_qscale: i32,
    pub pict_type: i32,
    pub droppable: i32,

    pub bdsp: BlockDSPContext,
    pub h264chroma: H264ChromaContext,
    pub hdsp: HpelDSPContext,
    pub idsp: IDCTDSPContext,
    pub qdsp: QpelDSPContext,
    pub vdsp: VideoDSPContext,
    pub p_field_mv_table_base: Vec<i16>,

    pub mv_dir: i32,
    pub mv_type: i32,
    pub mv: [[[i32; 2]; 4]; 2],
    pub field_select: [[i32; 2]; 2],
    pub last_mv: [[[i32; 2]; 2]; 2],
    pub no_rounding: i32,

    pub mb_x: i32,
    pub mb_y: i32,
    pub mb_intra: i32,
    pub block_index: [i32; 6],
    pub block_wrap: [i32; 6],
    pub dest: [usize; 3],
    pub mb_index2xy: Vec<i32>,

    pub intra_matrix: [u16; 64],
    pub chroma_intra_matrix: [u16; 64],
    pub inter_matrix: [u16; 64],
    pub chroma_inter_matrix: [u16; 64],

    pub resync_mb_x: i32,
    pub resync_mb_y: i32,

    pub mtype: i32,
    pub obmc: i32,
    pub h263_aic_dir: i32,

    pub studio_profile: i32,
    pub last_time_base: i32,
    pub time_base: i32,
    pub time: i64,
    pub last_non_b_time: i64,
    pub pp_time: u16,
    pub pb_time: u16,
    pub pp_field_time: u16,
    pub pb_field_time: u16,
    pub mcsel: i32,
    pub quarter_sample: i32,
    pub low_delay: i32,

    pub first_slice_line: i32,
    pub msmpeg4_version: i32,
    pub inter_intra_pred: i32,
    pub mspel: i32,

    pub progressive_sequence: i32,
    pub mpeg_f_code: [[i32; 2]; 2],
    pub picture_structure: i32,
    pub intra_dc_precision: i32,
    pub frame_pred_frame_dct: i32,
    pub top_field_first: i32,
    pub concealment_motion_vectors: i32,
    pub q_scale_type: i32,
    pub intra_vlc_format: i32,
    pub alternate_scan: i32,
    pub repeat_first_field: i32,
    pub chroma_420_type: i32,
    pub chroma_format: i32,
    pub chroma_x_shift: i32,
    pub chroma_y_shift: i32,
    pub progressive_frame: i32,
    pub full_pel: [i32; 2],
    pub interlaced_dct: i32,
    pub first_field: i32,

    pub dct_unquantize_intra: Option<DctUnquantizeFn>,
    pub dct_unquantize_inter: Option<DctUnquantizeFn>,

    pub context_reinit: i32,
    pub slice_ctx_size: u32,

    // WMV2 (wmv2dec.c)
    pub abt_type_table: [i32; 6],
    pub abt_block2: [[i16; 64]; 6],
    pub hshift: i32,
    pub put_mspel_pixels_tab: [MspelFn; 8],

    // MPEG-4 sprite / studio (mpeg4videodec.c)
    pub sprite_offset: [[i32; 2]; 2],
    pub sprite_delta: [[i32; 2]; 2],
    pub sprite_warping_accuracy: i32,
    pub real_sprite_warping_points: i32,
    pub dpcm_direction: i32,
    pub block32: [[i16; 64]; 12],
    pub dpcm_macroblock: [[u16; 256]; 3],
    pub mdsp: Mpeg4VideoDSPContext,

    /// `avctx->draw_horiz_band` (not modeled on the local AVCodecContext).
    pub draw_horiz_band: Option<DrawHorizBandFn>,
}

impl MpegEncContext {
    /// `ff_mpv_common_defaults()` + field initialisation for a decoder context.
    /// The caller sets `avctx`-dependent fields (width/height/codec_id/...) before
    /// calling `ff_mpv_decode_init`.
    pub fn new(avctx: Rc<RefCell<AVCodecContext>>) -> Self {
        let mut s = Self {
            avctx,
            y_dc_scale: 0,
            c_dc_scale: 0,
            ac_pred: 0,
            block_last_index: [-1; 12],
            h263_aic: 0,
            inter_scantable: ScanTable::default(),
            intra_scantable: ScanTable::default(),
            width: 0,
            height: 0,
            out_format: FMT_MPEG1,
            h263_pred: 0,
            codec_id: AV_CODEC_ID_NONE,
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
            slice_context_count: 1,
            last_pic: MPVWorkPicture::default(),
            next_pic: MPVWorkPicture::default(),
            cur_pic: MPVWorkPicture::default(),
            dc_val_base: Vec::new(),
            dc_val: 0,
            y_dc_scale_table: Vec::new(),
            c_dc_scale_table: Vec::new(),
            chroma_qscale_table: Vec::new(),
            coded_block_base: Vec::new(),
            coded_block: 0,
            ac_val_base: Vec::new(),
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
            mv_dir: 0,
            mv_type: 0,
            mv: [[[0; 2]; 4]; 2],
            field_select: [[0; 2]; 2],
            last_mv: [[[0; 2]; 2]; 2],
            no_rounding: 0,
            mb_x: 0,
            mb_y: 0,
            mb_intra: 0,
            block_index: [0; 6],
            block_wrap: [0; 6],
            dest: [0; 3],
            mb_index2xy: Vec::new(),
            intra_matrix: [0; 64],
            chroma_intra_matrix: [0; 64],
            inter_matrix: [0; 64],
            chroma_inter_matrix: [0; 64],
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
            progressive_sequence: 1,
            mpeg_f_code: [[0; 2]; 2],
            picture_structure: PICT_FRAME,
            intra_dc_precision: 0,
            frame_pred_frame_dct: 0,
            top_field_first: 0,
            concealment_motion_vectors: 0,
            q_scale_type: 0,
            intra_vlc_format: 0,
            alternate_scan: 0,
            repeat_first_field: 0,
            chroma_420_type: 0,
            chroma_format: CHROMA_420,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            progressive_frame: 1,
            full_pel: [0; 2],
            interlaced_dct: 0,
            first_field: 0,
            dct_unquantize_intra: None,
            dct_unquantize_inter: None,
            context_reinit: 0,
            slice_ctx_size: 0,
            abt_type_table: [0; 6],
            abt_block2: [[0; 64]; 6],
            hshift: 0,
            put_mspel_pixels_tab: [put_mspel8_mc00_c; 8],
            sprite_offset: [[0; 2]; 2],
            sprite_delta: [[0; 2]; 2],
            sprite_warping_accuracy: 0,
            real_sprite_warping_points: 0,
            dpcm_direction: 0,
            block32: [[0; 64]; 12],
            dpcm_macroblock: [[0; 256]; 3],
            mdsp: Mpeg4VideoDSPContext::default(),
            draw_horiz_band: None,
        };
        // ff_mpv_common_defaults
        s.chroma_qscale_table = FF_DEFAULT_CHROMA_QSCALE_TABLE.to_vec();
        s.progressive_frame = 1;
        s.progressive_sequence = 1;
        s.picture_structure = PICT_FRAME;
        s.slice_context_count = 1;
        s
    }

    /// Immutable view of the AVCodecContext.
    #[inline]
    pub fn avctx(&self) -> std::cell::Ref<'_, AVCodecContext> {
        self.avctx.borrow()
    }

    /// `s->avctx->flags & AV_CODEC_FLAG_GRAY`.
    #[inline]
    pub fn gray(&self) -> bool {
        self.avctx.borrow().flags() & AV_CODEC_FLAG_GRAY != 0
    }

    /// `s->avctx->lowres`.
    #[inline]
    pub fn lowres(&self) -> i32 {
        self.avctx.borrow().lowres()
    }

    /// `s->avctx->debug`.
    #[inline]
    pub fn debug(&self) -> i64 {
        self.avctx.borrow().option_int("debug")
    }

    /// `s->avctx->skip_idct`.
    #[inline]
    pub fn skip_idct(&self) -> i64 {
        self.avctx.borrow().option_int("skip_idct")
    }

    /// `s->avctx->bits_per_raw_sample`.
    #[inline]
    pub fn bits_per_raw_sample(&self) -> i32 {
        self.avctx.borrow().option_int("bits_per_raw_sample") as i32
    }

    /// `s->avctx->export_side_data`.
    #[inline]
    pub fn export_side_data(&self) -> i64 {
        self.avctx.borrow().option_int("export_side_data")
    }

    /// `s->avctx->active_thread_type`.
    #[inline]
    pub fn active_thread_type(&self) -> i64 {
        self.avctx.borrow().option_int("thread_type")
    }
}

/// `ff_default_chroma_qscale_table` (mpegvideodata.c).
pub const FF_DEFAULT_CHROMA_QSCALE_TABLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 26, 27, 28, 29, 30, 31,
];

/// `ff_mpeg12_dc_scale_table` (mpegvideodata.c) — used as the default
/// `y_dc_scale_table` / `c_dc_scale_table` (the decoder overrides them).
pub const FF_MPEG12_DC_SCALE_TABLE: [[u8; 32]; 4] = [
    [8; 32],
    [4; 32],
    [2; 32],
    [1; 32],
];

// ============================================================================
// H264_CHROMA_MC (mpegvideo_dec.c) — the 1-wide chroma MC kernels installed
// at h264chroma.{put,avg}_h264_chroma_pixels_tab[3] by ff_mpv_decode_init.
// ============================================================================

/// `op_put(a, b)`: `a = (((b) + 32) >> 6)`.
#[inline]
fn h264_chroma_op_put(a: u8, b: i32) -> u8 {
    (((b + 32) >> 6).clamp(0, 255)) as u8
}

/// `op_avg(a, b)`: `a = (((a) + (((b) + 32) >> 6) + 1) >> 1)`.
#[inline]
fn h264_chroma_op_avg(a: u8, b: i32) -> u8 {
    let v = (b + 32) >> 6;
    (((i32::from(a) + v + 1) >> 1).clamp(0, 255)) as u8
}

/// `put_h264_chroma_mc1()` — `H264_CHROMA_MC(put_, op_put)`.
pub fn put_h264_chroma_mc1(
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    h: i32,
    x: i32,
    y: i32,
) {
    debug_assert!(x < 8 && y < 8 && x >= 0 && y >= 0);
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let mut di: isize = 0;
    let mut si: isize = 0;
    if d != 0 {
        for _ in 0..h {
            let v = a * rd_u8(src, si)
                + b * rd_u8(src, si + 1)
                + c * rd_u8(src, si + stride)
                + d * rd_u8(src, si + stride + 1);
            dst[di as usize] = h264_chroma_op_put(dst[di as usize], v);
            di += stride;
            si += stride;
        }
    } else if b + c != 0 {
        let e = b + c;
        let step: isize = if c != 0 { stride } else { 1 };
        for _ in 0..h {
            let v = a * rd_u8(src, si) + e * rd_u8(src, si + step);
            dst[di as usize] = h264_chroma_op_put(dst[di as usize], v);
            di += stride;
            si += stride;
        }
    } else {
        for _ in 0..h {
            let v = a * rd_u8(src, si);
            dst[di as usize] = h264_chroma_op_put(dst[di as usize], v);
            di += stride;
            si += stride;
        }
    }
}

/// `avg_h264_chroma_mc1()` — `H264_CHROMA_MC(avg_, op_avg)`.
pub fn avg_h264_chroma_mc1(
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    h: i32,
    x: i32,
    y: i32,
) {
    debug_assert!(x < 8 && y < 8 && x >= 0 && y >= 0);
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let mut di: isize = 0;
    let mut si: isize = 0;
    if d != 0 {
        for _ in 0..h {
            let v = a * rd_u8(src, si)
                + b * rd_u8(src, si + 1)
                + c * rd_u8(src, si + stride)
                + d * rd_u8(src, si + stride + 1);
            dst[di as usize] = h264_chroma_op_avg(dst[di as usize], v);
            di += stride;
            si += stride;
        }
    } else if b + c != 0 {
        let e = b + c;
        let step: isize = if c != 0 { stride } else { 1 };
        for _ in 0..h {
            let v = a * rd_u8(src, si) + e * rd_u8(src, si + step);
            dst[di as usize] = h264_chroma_op_avg(dst[di as usize], v);
            di += stride;
            si += stride;
        }
    } else {
        for _ in 0..h {
            let v = a * rd_u8(src, si);
            dst[di as usize] = h264_chroma_op_avg(dst[di as usize], v);
            di += stride;
            si += stride;
        }
    }
}

/// Bounds-checked byte read used by the chroma MC kernels (the C reads are
/// in-bounds thanks to the edge borders; this keeps the safe port panic-free
/// on malformed strides by returning 0 out of range).
#[inline]
fn rd_u8(buf: &[u8], idx: isize) -> i32 {
    if idx >= 0 && (idx as usize) < buf.len() {
        buf[idx as usize] as i32
    } else {
        0
    }
}

// ============================================================================
// mpegvideo.c — dsp_init / ff_mpv_idct_init / ff_mpv_init_context_frame /
// ff_mpv_free_context_frame / ff_mpv_init_duplicate_contexts / ff_mpv_common_end /
// ff_init_block_index / ff_set_qscale
// ============================================================================

/// `dsp_init()` (`mpegvideo.c`): the decoder-relevant DSP initialisation.
fn dsp_init(s: &mut MpegEncContext) {
    ff_blockdsp_init(&mut s.bdsp);
    let flags = s.avctx.borrow().flags();
    ff_hpeldsp_init(&mut s.hdsp, flags as i32);
    let bpc = s.bits_per_raw_sample();
    ff_videodsp_init(&mut s.vdsp, bpc);

    if s.debug() & FF_DEBUG_NOMC != 0 {
        // gray16 / gray8 replace the width-16 / width-8 put/avg/no_rnd tabs.
        for i in 0..4 {
            s.hdsp.avg_pixels_tab[0][i] = gray16;
            s.hdsp.put_pixels_tab[0][i] = gray16;
            if let Some(f) = s.hdsp.put_no_rnd_pixels_tab[0].get_mut(i) {
                *f = Some(gray16);
            }
            s.hdsp.avg_pixels_tab[1][i] = gray8;
            s.hdsp.put_pixels_tab[1][i] = gray8;
            if let Some(f) = s.hdsp.put_no_rnd_pixels_tab[1].get_mut(i) {
                *f = Some(gray8);
            }
        }
    }
}

/// `gray16()` / `gray8()` (`mpegvideo.c`): fill with 128 (FF_DEBUG_NOMC).
fn gray16(dst: &mut [u8], _src: &[u8], linesize: isize, h: i32) {
    for i in 0..h {
        let off = (i as isize * linesize) as usize;
        let end = (off + 16).min(dst.len());
        if off < end {
            dst[off..end].fill(128);
        }
    }
}
fn gray8(dst: &mut [u8], _src: &[u8], linesize: isize, h: i32) {
    for i in 0..h {
        let off = (i as isize * linesize) as usize;
        let end = (off + 8).min(dst.len());
        if off < end {
            dst[off..end].fill(128);
        }
    }
}

/// `ff_mpv_idct_init()` (`mpegvideo.c`).
pub fn ff_mpv_idct_init(s: &mut MpegEncContext) {
    if s.codec_id == AV_CODEC_ID_MPEG4 {
        s.idsp.mpeg4_studio_profile = s.studio_profile != 0;
    }
    let avctx = s.avctx.borrow();
    ff_idctdsp_init(&mut s.idsp, &avctx);
    drop(avctx);

    let zigzag: &'static [u8; 64] = &crate::mathtables::FF_ZIGZAG_DIRECT;
    let alt: &'static [u8; 64] = &crate::mpeg12_tables::ALTERNATE_VERTICAL_SCAN;
    if s.alternate_scan != 0 {
        ff_init_scantable(&s.idsp.idct_permutation, &mut s.inter_scantable, alt);
        ff_init_scantable(&s.idsp.idct_permutation, &mut s.intra_scantable, alt);
    } else {
        ff_init_scantable(&s.idsp.idct_permutation, &mut s.inter_scantable, zigzag);
        ff_init_scantable(&s.idsp.idct_permutation, &mut s.intra_scantable, zigzag);
    }
}

/// `ff_mpeg_er_init()` — error resilience is a separate module
/// (`mpeg_er.rs`); the decoder path returns 0 (no ER context allocated).
fn ff_mpeg_er_init(_s: &mut MpegEncContext) -> i32 {
    0
}

/// `ff_mpv_init_context_frame()` (`mpegvideo.c`), decoder build (`encoding == 0`,
/// `HAVE_THREADS == 0`).  Allocates the context-level tables; the per-picture
/// tables are allocated by `ff_mpv_alloc_pic_accessories`.
pub fn ff_mpv_init_context_frame(s: &mut MpegEncContext) -> i32 {
    let nb_slices: i32 = 1; // HAVE_THREADS == 0
    let mut mb_height: i32;

    if s.codec_id == AV_CODEC_ID_MPEG2VIDEO && s.progressive_sequence == 0 {
        s.mb_height = (s.height + 31) / 32 * 2;
    } else {
        s.mb_height = (s.height + 15) / 16;
    }

    if nb_slices > MAX_THREADS as i32 || (nb_slices > s.mb_height && s.mb_height != 0) {
        let max_slices = if s.mb_height != 0 {
            ffmin(MAX_THREADS as i32, s.mb_height)
        } else {
            MAX_THREADS as i32
        };
        let avctx = s.avctx.borrow();
        av_log(
            Some(&avctx.opts),
            AV_LOG_WARNING,
            &format!("too many threads/slices ({nb_slices}), reducing to {max_slices}\n"),
        );
        drop(avctx);
    }
    let nb_slices = if nb_slices > MAX_THREADS as i32 || (nb_slices > s.mb_height && s.mb_height != 0) {
        if s.mb_height != 0 {
            ffmin(MAX_THREADS as i32, s.mb_height)
        } else {
            MAX_THREADS as i32
        }
    } else {
        nb_slices
    };
    s.slice_context_count = nb_slices;

    // VC-1 can change progressive/interlaced per frame: allocate for both.
    mb_height = if s.msmpeg4_version == 5 /* MSMP4_VC1 */ {
        ffalign(s.mb_height, 2)
    } else {
        s.mb_height
    };

    s.mb_width = (s.width + 15) / 16;
    s.mb_stride = s.mb_width + 1;
    s.b8_stride = s.mb_width * 2 + 1;
    let mb_array_size = mb_height * s.mb_stride;
    let mv_table_size = (mb_height + 2) * s.mb_stride + 1;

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

    s.mb_index2xy = vec![0; (s.mb_num + 1) as usize];
    for y in 0..s.mb_height {
        for x in 0..s.mb_width {
            s.mb_index2xy[(x + y * s.mb_width) as usize] = x + y * s.mb_stride;
        }
    }
    s.mb_index2xy[(s.mb_height * s.mb_width) as usize] =
        (s.mb_height - 1) * s.mb_stride + s.mb_width;

    // interlaced direct mode decoding tables (MPEG-4 / INTERLACED_ME)
    let flags = s.avctx.borrow().flags();
    if s.codec_id == AV_CODEC_ID_MPEG4 || flags & AV_CODEC_FLAG_INTERLACED_ME != 0 {
        let tmp = vec![0i16; (mv_table_size * 4) as usize];
        s.p_field_mv_table_base = tmp;
        // p_field_mv_table[i][j] views are not used by the decoder paths.
        if s.codec_id == AV_CODEC_ID_MPEG4 {
            // cbp, pred_dir (decoder)
            s.cbp_table = vec![0; mb_array_size as usize];
            s.pred_dir_table = vec![0; mb_array_size as usize];
        }
    }
    drop(flags);

    if s.msmpeg4_version >= 2 /* MSMP4_V3 */ {
        s.coded_block_base = vec![0; y_size as usize];
        s.coded_block = (s.b8_stride + 1) as usize;
    }

    if s.h263_pred != 0 || s.h263_aic != 0 || s.encoding == 0 {
        let allslice_yc_size = yc_size; // encoding == 0
        if s.out_format == FMT_H263 {
            s.ac_val_base = vec![0i16; (allslice_yc_size * 16) as usize];
            s.ac_val = ((s.b8_stride + 1) * 16) as usize;
        }
        s.dc_val_base = vec![1024i16; allslice_yc_size as usize];
        s.dc_val = (s.b8_stride + 1) as usize;
    }

    s.mbskip_table = vec![0; (mb_array_size + 2) as usize];
    s.mbintra_table = vec![0; mb_array_size as usize];

    s.buffer_pools.alloc_mb_width = s.mb_width;
    s.buffer_pools.alloc_mb_height = mb_height;
    s.buffer_pools.alloc_mb_stride = s.mb_stride;

    ff_mpeg_er_init(s)
}

/// `ff_mpv_common_init()` (`mpegvideo.c`).
pub fn ff_mpv_common_init(s: &mut MpegEncContext) -> i32 {
    {
        let a = s.avctx.borrow();
        if a.pix_fmt() == AV_PIX_FMT_NONE {
            av_log(
                Some(&a.opts),
                AV_LOG_ERROR,
                "decoding to AV_PIX_FMT_NONE is not supported.\n",
            );
            return -22; // AVERROR(EINVAL)
        }
        if (s.width != 0 || s.height != 0) && av_image_check_size(s.width as u32, s.height as u32) != 0 {
            return -22;
        }
    }

    dsp_init(s);

    // set chroma shifts
    let ret = match av_pix_fmt_get_chroma_sub_sample(s.avctx.borrow().pix_fmt()) {
        Ok((x, y)) => {
            s.chroma_x_shift = x;
            s.chroma_y_shift = y;
            0
        }
        Err(e) => e,
    };
    if ret != 0 {
        return ret;
    }

    let ret = ff_mpv_init_context_frame(s);
    if ret != 0 {
        ff_mpv_common_end(s);
        return ret;
    }

    s.context_initialized = 1;

    if s.encoding == 0 {
        let ret = ff_mpv_init_duplicate_contexts(s);
        if ret < 0 {
            ff_mpv_common_end(s);
            return ret;
        }
    }
    0
}

/// `ff_mpv_free_context_frame()` (`mpegvideo.c`).
pub fn ff_mpv_free_context_frame(s: &mut MpegEncContext) {
    s.sc.edge_emu_buffer.clear();
    s.sc.scratchpad_buf.clear();
    s.sc.obmc_scratchpad = 0;
    s.sc.linesize = 0;

    s.buffer_pools = BufferPoolContext::default();
    s.p_field_mv_table_base.clear();
    s.ac_val_base.clear();
    s.dc_val_base.clear();
    s.coded_block_base.clear();
    s.mbintra_table.clear();
    s.cbp_table.clear();
    s.pred_dir_table.clear();
    s.mbskip_table.clear();
    s.mb_index2xy.clear();

    s.linesize = 0;
    s.uvlinesize = 0;
}

/// `ff_mpv_init_duplicate_contexts()` (`mpegvideo.c`).  Single-threaded: only
/// the start/end MB row bookkeeping is kept.
pub fn ff_mpv_init_duplicate_contexts(s: &mut MpegEncContext) -> i32 {
    let nb_slices = s.slice_context_count;
    s.start_mb_y = 0;
    s.end_mb_y = if nb_slices > 1 {
        (s.mb_height + nb_slices / 2) / nb_slices
    } else {
        s.mb_height
    };
    0
}

/// `ff_mpv_common_end()` (`mpegvideo.c`).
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

/// `ff_init_block_index()` (`mpegvideo.c`).  Sets `block_index`, `block_wrap`
/// and `dest` (as byte offsets *relative to the plane origin*, i.e. the
/// `data_offset` the plane slices start at).
///
/// Upstream computes `cur_pic.data[i] + (mb_x - 1) << width_of_mb` because its
/// picture `data[i]` points one macroblock past the edge-border origin.  The
/// local plane slices start at the border origin (`data_offset`), so the
/// equivalent offset is `mb_x << width_of_mb` (no `- 1`, no `data_offset`) —
/// the same convention as `mpeg12.rs` / `h263_impl.rs`.
pub fn ff_init_block_index(s: &mut MpegEncContext) {
    let linesize = s.cur_pic.linesize[0]; // not s->linesize (wrong for field pics)
    let uvlinesize = s.cur_pic.linesize[1];
    let width_of_mb = (4 + (s.bits_per_raw_sample() > 8) as i32) - s.lowres();
    let height_of_mb = 4 - s.lowres();

    s.block_index[0] = s.b8_stride * (s.mb_y * 2) - 2 + s.mb_x * 2;
    s.block_index[1] = s.b8_stride * (s.mb_y * 2) - 1 + s.mb_x * 2;
    s.block_index[2] = s.b8_stride * (s.mb_y * 2 + 1) - 2 + s.mb_x * 2;
    s.block_index[3] = s.b8_stride * (s.mb_y * 2 + 1) - 1 + s.mb_x * 2;
    s.block_index[4] = s.mb_stride * (s.mb_y + 1) + s.b8_stride * s.mb_height * 2 + s.mb_x - 1;
    s.block_index[5] =
        s.mb_stride * (s.mb_y + s.mb_height + 2) + s.b8_stride * s.mb_height * 2 + s.mb_x - 1;

    s.dest[0] = (s.mb_x as usize) << width_of_mb;
    s.dest[1] = (s.mb_x as usize) << (width_of_mb - s.chroma_x_shift);
    s.dest[2] = s.dest[1];

    if s.picture_structure == PICT_FRAME {
        s.dest[0] = (s.dest[0] as isize + (s.mb_y as isize * linesize << height_of_mb)) as usize;
        s.dest[1] = (s.dest[1] as isize
            + (s.mb_y as isize * uvlinesize << (height_of_mb - s.chroma_y_shift)))
            as usize;
        s.dest[2] = (s.dest[2] as isize
            + (s.mb_y as isize * uvlinesize << (height_of_mb - s.chroma_y_shift)))
            as usize;
    } else {
        s.dest[0] = (s.dest[0] as isize
            + ((s.mb_y >> 1) as isize * linesize << height_of_mb))
            as usize;
        s.dest[1] = (s.dest[1] as isize
            + ((s.mb_y >> 1) as isize * uvlinesize << (height_of_mb - s.chroma_y_shift)))
            as usize;
        s.dest[2] = (s.dest[2] as isize
            + ((s.mb_y >> 1) as isize * uvlinesize << (height_of_mb - s.chroma_y_shift)))
            as usize;
        debug_assert!((s.mb_y & 1) == (s.picture_structure == PICT_BOTTOM_FIELD) as i32);
    }
}

/// `ff_set_qscale()` (`mpegvideo.c`).
pub fn ff_set_qscale(s: &mut MpegEncContext, qscale: i32) {
    let mut qscale = qscale;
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
// mpegpicture.c — framesize_alloc / pic_check_linesize / alloc_pic_accessories /
// unref_picture / workpic_from_pic / replace_picture
// ============================================================================

/// `ff_mpv_framesize_alloc()` (`mpegpicture.c`).
pub fn ff_mpv_framesize_alloc(avctx: &AVCodecContext, sc: &mut ScratchpadContext, linesize: i32) -> i32 {
    const EMU_EDGE_HEIGHT: i32 = 4 * 70;
    let linesizeabs = linesize.abs();
    let alloc_size = ffalign(linesizeabs + 64, 32);

    if linesizeabs <= sc.linesize {
        return 0;
    }
    if avctx.option_int("hwaccel") != 0 {
        return 0;
    }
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
        return -12; // AVERROR(ENOMEM)
    }

    sc.edge_emu_buffer = vec![0; (alloc_size * EMU_EDGE_HEIGHT) as usize];
    sc.scratchpad_buf = vec![0; (alloc_size * 4 * 16 * 2) as usize];
    sc.linesize = linesizeabs;
    sc.obmc_scratchpad = 16;
    0
}

/// `ff_mpv_pic_check_linesize()` (`mpegpicture.c`).
pub fn ff_mpv_pic_check_linesize(
    logctx: Option<&rustmpeg_util::opt::OptObject>,
    f: &AVFrame,
    linesizep: &mut isize,
    uvlinesizep: &mut isize,
) -> i32 {
    let linesize = *linesizep;
    let uvlinesize = *uvlinesizep;

    if (linesize != 0 && linesize != f.linesize[0] as isize)
        || (uvlinesize != 0 && uvlinesize != f.linesize[1] as isize)
    {
        if let Some(l) = logctx {
            av_log(
                Some(l),
                AV_LOG_ERROR,
                &format!(
                    "Stride change unsupported: linesize={linesize}/{} uvlinesize={uvlinesize}/{}\n",
                    f.linesize[0], f.linesize[1]
                ),
            );
        }
        return AVERROR_PATCHWELCOME;
    }

    if av_pix_fmt_count_planes(f.format).map(|n| n > 2).unwrap_or(false)
        && f.linesize[1] != f.linesize[2]
    {
        if let Some(l) = logctx {
            av_log(Some(l), AV_LOG_ERROR, "uv stride mismatch unsupported\n");
        }
        return AVERROR_PATCHWELCOME;
    }
    *linesizep = f.linesize[0] as isize;
    *uvlinesizep = f.linesize[1] as isize;
    0
}

/// `alloc_picture_tables()` (`mpegpicture.c`): allocate the per-picture MB
/// tables and set the `+ 2 * mb_stride + 1` borders.
fn alloc_picture_tables(pools: &BufferPoolContext, pic: &mut MPVPicture, mb_height: i32) -> i32 {
    pic.qscale_table_base = vec![0; (pools.alloc_mb_stride * (mb_height + 2) + 1) as usize];
    pic.mb_type_base = vec![0; (pools.alloc_mb_stride * (mb_height + 2) + 1) as usize];
    // motion_val / ref_index pools are only allocated for FMT_H263 / MVS export;
    // allocate them unconditionally so the pointers are always valid (C leaves
    // them NULL otherwise and the decoder paths that read them are H.263-only).
    let b8_array_size = pools.alloc_mb_stride * 2 * mb_height;
    let mv_size = 2 * (b8_array_size + 4);
    let ref_index_size = 4 * pools.alloc_mb_stride * (mb_height + 2);
    for i in 0..2 {
        pic.motion_val_base[i] = vec![0; (mv_size * 2) as usize];
        pic.motion_val[i] = 4;
        pic.ref_index[i] = vec![0; ref_index_size as usize];
    }

    pic.mb_width = pools.alloc_mb_width;
    pic.mb_height = mb_height;
    pic.mb_stride = pools.alloc_mb_stride;

    pic.qscale_table = (2 * pic.mb_stride + 1) as usize;
    pic.mb_type = (2 * pic.mb_stride + 1) as usize;
    0
}

/// `ff_mpv_alloc_pic_accessories()` (`mpegpicture.c`).
pub fn ff_mpv_alloc_pic_accessories(
    avctx: &AVCodecContext,
    wpic: &mut MPVWorkPicture,
    sc: &mut ScratchpadContext,
    pools: &BufferPoolContext,
    mb_height: i32,
) -> i32 {
    let ret = {
        let pic = wpic.ptr.as_ref().expect("picture");
        let linesize = pic.borrow().f.linesize[0];
        ff_mpv_framesize_alloc(avctx, sc, linesize)
    };
    if ret < 0 {
        return ret;
    }
    {
        let mut pic = wpic.ptr.as_ref().expect("picture").borrow_mut();
        let ret = alloc_picture_tables(pools, &mut pic, mb_height);
        if ret < 0 {
            return ret;
        }
        let (data, linesize) = {
            let mut d = [0usize; MPV_MAX_PLANES];
            let mut l = [0isize; MPV_MAX_PLANES];
            for i in 0..MPV_MAX_PLANES {
                d[i] = pic.f.data_offset[i];
                l[i] = pic.f.linesize[i] as isize;
            }
            (d, l)
        };
        wpic.data = data;
        wpic.linesize = linesize;
        wpic.reference = pic.reference;
    }
    0
}

/// `ff_mpv_unref_picture()` (`mpegpicture.c`).
pub fn ff_mpv_unref_picture(pic: &mut MPVWorkPicture) {
    pic.ptr = None;
    *pic = MPVWorkPicture::default();
}

/// `ff_mpv_workpic_from_pic()` (`mpegpicture.c`).
pub fn ff_mpv_workpic_from_pic(wpic: &mut MPVWorkPicture, pic: Option<&PicRef>) {
    wpic.ptr = pic.cloned();
    if let Some(p) = pic {
        let b = p.borrow();
        wpic.set_from_pic(&b);
    } else {
        *wpic = MPVWorkPicture::default();
    }
}

/// `ff_mpv_replace_picture()` (`mpegpicture.c`).
pub fn ff_mpv_replace_picture(dst: &mut MPVWorkPicture, src: &MPVWorkPicture) {
    debug_assert!(!std::ptr::eq(dst, src));
    dst.ptr = src.ptr.clone();
    dst.data = src.data;
    dst.linesize = src.linesize;
    dst.reference = src.reference;
}

// ============================================================================
// mpegvideo_dec.c — init / close / frame lifecycle
// ============================================================================

/// `ff_mpv_common_defaults()` (`mpegvideo.c`).
pub fn ff_mpv_common_defaults(s: &mut MpegEncContext) {
    s.chroma_qscale_table = FF_DEFAULT_CHROMA_QSCALE_TABLE.to_vec();
    s.progressive_frame = 1;
    s.progressive_sequence = 1;
    s.picture_structure = PICT_FRAME;
    s.slice_context_count = 1;
}

/// `ff_mpv_decode_init()` (`mpegvideo_dec.c`).
pub fn ff_mpv_decode_init(s: &mut MpegEncContext, avctx: Rc<RefCell<AVCodecContext>>) -> i32 {
    ff_mpv_common_defaults(s);

    s.avctx = avctx;
    {
        let a = s.avctx.borrow();
        s.width = a.coded_width;
        s.height = a.coded_height;
        s.codec_id = a.codec_id;
        s.workaround_bugs = a.option_int("workaround_bugs") as i32;
        s.codec_tag = ff_toupper4(a.codec_tag());
    }

    ff_mpv_idct_init(s);

    ff_h264chroma_init(&mut s.h264chroma, 8); // for lowres
    // Lowres may use the width-2 functions with a height of 1, yet the H.264
    // decoder uses them with at least two rows.  Override with the C versions
    // so the ASM functions can process two rows at a time.
    s.h264chroma.avg_h264_chroma_pixels_tab[2] =
        rustmpeg_codec_core::h264chroma::ff_avg_h264_chroma_mc2_8_c;
    s.h264chroma.put_h264_chroma_pixels_tab[2] =
        rustmpeg_codec_core::h264chroma::ff_put_h264_chroma_mc2_8_c;
    s.h264chroma.avg_h264_chroma_pixels_tab[3] = avg_h264_chroma_mc1;
    s.h264chroma.put_h264_chroma_pixels_tab[3] = put_h264_chroma_mc1;

    // VC-1 can call this multiple times.
    if s.picture_pool.is_some() {
        return 0;
    }

    let thread_status = ff_thread_sync_ref(&s.avctx.borrow(), 0);
    if thread_status != FF_THREAD_IS_COPY {
        s.picture_pool = Some(Rc::new(PicturePool::new(
            (thread_status != FF_THREAD_NO_FRAME_THREADING) as i32,
        )));
    }
    0
}

/// `ff_mpeg_update_thread_context()` (`mpegvideo_dec.c`).
///
/// Rust adaptation: takes the two `MpegEncContext`s directly (the local model
/// has no `avctx->priv_data`).
pub fn ff_mpeg_update_thread_context(s: &mut MpegEncContext, s1: &MpegEncContext) -> i32 {
    let mut ret: i32 = 0;

    // if (dst == src) return 0;  — the caller guarantees distinct contexts.
    debug_assert!(!std::ptr::eq(s, s1));

    if s.height != s1.height || s.width != s1.width || s.context_reinit != 0 {
        s.height = s1.height;
        s.width = s1.width;
        let r = ff_mpv_common_frame_size_change(s);
        if r < 0 {
            return r;
        }
        ret = 1;
    }

    s.quarter_sample = s1.quarter_sample;

    ff_mpv_replace_picture(&mut s.cur_pic, &s1.cur_pic);
    ff_mpv_replace_picture(&mut s.last_pic, &s1.last_pic);
    ff_mpv_replace_picture(&mut s.next_pic, &s1.next_pic);

    s.linesize = s1.linesize;
    s.uvlinesize = s1.uvlinesize;

    // Error/bug resilience
    s.workaround_bugs = s1.workaround_bugs;

    // MPEG-4 timing info: last_time_base ..= pb_field_time
    s.last_time_base = s1.last_time_base;
    s.time_base = s1.time_base;
    s.time = s1.time;
    s.last_non_b_time = s1.last_non_b_time;
    s.pp_time = s1.pp_time;
    s.pb_time = s1.pb_time;
    s.pp_field_time = s1.pp_field_time;
    s.pb_field_time = s1.pb_field_time;

    // B-frame info
    s.low_delay = s1.low_delay;

    // MPEG-2/interlacing info: progressive_sequence ..= first_field
    s.progressive_sequence = s1.progressive_sequence;
    s.mpeg_f_code = s1.mpeg_f_code;
    s.picture_structure = s1.picture_structure;
    s.intra_dc_precision = s1.intra_dc_precision;
    s.frame_pred_frame_dct = s1.frame_pred_frame_dct;
    s.top_field_first = s1.top_field_first;
    s.concealment_motion_vectors = s1.concealment_motion_vectors;
    s.q_scale_type = s1.q_scale_type;
    s.intra_vlc_format = s1.intra_vlc_format;
    s.alternate_scan = s1.alternate_scan;
    s.repeat_first_field = s1.repeat_first_field;
    s.chroma_420_type = s1.chroma_420_type;
    s.chroma_format = s1.chroma_format;
    s.chroma_x_shift = s1.chroma_x_shift;
    s.chroma_y_shift = s1.chroma_y_shift;
    s.progressive_frame = s1.progressive_frame;
    s.full_pel = s1.full_pel;
    s.interlaced_dct = s1.interlaced_dct;
    s.first_field = s1.first_field;

    ret
}

/// `ff_mpv_decode_close()` (`mpegvideo_dec.c`).
///
/// Rust adaptation: takes the `MpegEncContext` directly.
pub fn ff_mpv_decode_close(s: &mut MpegEncContext) -> i32 {
    s.picture_pool = None;
    ff_mpv_common_end(s);
    0
}

/// `ff_mpv_common_frame_size_change()` (`mpegvideo_dec.c`).
pub fn ff_mpv_common_frame_size_change(s: &mut MpegEncContext) -> i32 {
    let mut err: i32 = 0;

    if s.context_initialized == 0 {
        return -22; // AVERROR(EINVAL)
    }

    ff_mpv_free_context_frame(s);

    ff_mpv_unref_picture(&mut s.last_pic);
    ff_mpv_unref_picture(&mut s.next_pic);
    ff_mpv_unref_picture(&mut s.cur_pic);

    if (s.width != 0 || s.height != 0) && av_image_check_size(s.width as u32, s.height as u32) < 0
    {
        err = -22;
        return ff_mpv_frame_size_change_fail(s, err);
    }

    // set chroma shifts
    err = match av_pix_fmt_get_chroma_sub_sample(s.avctx.borrow().pix_fmt()) {
        Ok((x, y)) => {
            s.chroma_x_shift = x;
            s.chroma_y_shift = y;
            0
        }
        Err(e) => e,
    };
    if err < 0 {
        return ff_mpv_frame_size_change_fail(s, err);
    }

    err = ff_mpv_init_context_frame(s);
    if err != 0 {
        return ff_mpv_frame_size_change_fail(s, err);
    }

    // memset(s->thread_context, 0, ...); s->thread_context[0] = s;
    // (single-threaded model: nothing to clear)

    if s.width != 0 && s.height != 0 {
        err = ff_mpv_init_duplicate_contexts(s);
        if err < 0 {
            return ff_mpv_frame_size_change_fail(s, err);
        }
    }
    s.context_reinit = 0;
    0
}

/// `fail:` label of `ff_mpv_common_frame_size_change`.
fn ff_mpv_frame_size_change_fail(s: &mut MpegEncContext, err: i32) -> i32 {
    ff_mpv_free_context_frame(s);
    s.context_reinit = 1;
    err
}

/// mpegvideo picture allocation with edge borders.
///
/// Upstream `ff_thread_get_buffer` returns tightly-packed planes, but the
/// mpegvideo reconstruction writes at `data[0] + (mb_x - 1) * 16` (a 16-pixel
/// left edge for `mb_x == 0`) and the half-pel MC over-reads one column/row.
/// The local `av_frame_get_buffer` does not add those borders, so allocate
/// them here (the same convention as `mpeg12.rs` / `h263_impl.rs`).  The
/// visible pixels start at `data_offset[i]`; the result is a normal
/// single-buffer video `AVFrame`.
fn mpv_alloc_frame_buffer(frame: &mut AVFrame, avctx: &AVCodecContext) -> i32 {
    const EDGE_LUMA: usize = 32;
    const EDGE_CHROMA: usize = 16;
    let w = avctx.width();
    let h = avctx.height();
    if w <= 0 || h <= 0 {
        return -22;
    }
    let fmt = avctx.pix_fmt();
    if fmt < 0 {
        return -22;
    }
    frame.width = w;
    frame.height = h;
    frame.format = fmt;
    let nplanes = av_pix_fmt_count_planes(fmt).unwrap_or(1).max(1) as usize;
    let (cx, cy) = av_pix_fmt_get_chroma_sub_sample(fmt).unwrap_or((1, 1));
    // One buffer per plane (like the project's other decoders); the visible
    // pixels start at `data_offset[i]` = the edge-border origin.
    for b in frame.buf.iter_mut() {
        *b = None;
    }
    frame.data_offset = [0; AV_NUM_DATA_POINTERS];
    frame.linesize = [0; AV_NUM_DATA_POINTERS];
    for p in 0..3 {
        if p >= nplanes {
            break;
        }
        let (pw, ph, edge) = if p == 0 {
            (w as usize, h as usize, EDGE_LUMA)
        } else {
            (
                av_ceil_rshift(w, cx) as usize,
                av_ceil_rshift(h, cy) as usize,
                EDGE_CHROMA,
            )
        };
        let ls = ffalign((pw + 2 * edge) as i32, 32) as usize;
        let sz = ls * (ph + 2 * edge);
        frame.buf[p] = Some(AVBuffer::new(sz));
        frame.data_offset[p] = edge * ls + edge;
        frame.linesize[p] = ls as i32;
    }
    frame.extended_buf.clear();
    frame.extended_data_offset.clear();
    0
}

/// `alloc_picture()` (`mpegvideo_dec.c`, static).
fn alloc_picture(s: &mut MpegEncContext, dst: &mut MPVWorkPicture, reference: i32) -> i32 {
    let pool = s.picture_pool.as_ref().expect("picture_pool");
    let pic = pool.get().expect("picture alloc");
    dst.ptr = Some(pic.clone());
    dst.reference = 0;
    {
        let mut p = pic.borrow_mut();
        p.reference = reference;
    }

    let codec_id = s.avctx.borrow().codec_id;
    let mut ret: i32;
    if codec_id != AV_CODEC_ID_WMV3IMAGE
        && codec_id != AV_CODEC_ID_VC1IMAGE
        && codec_id != AV_CODEC_ID_MSS2
    {
        // ff_thread_get_buffer(avctx, pic->f, reference ? AV_GET_BUFFER_FLAG_REF : 0)
        let flags = if reference != 0 { AV_GET_BUFFER_FLAG_REF } else { 0 };
        let mut a = s.avctx.borrow_mut();
        let mut p = pic.borrow_mut();
        ret = ff_thread_get_buffer(&mut a, &mut p.f, flags);
        if ret >= 0 {
            // mpegvideo needs edge borders; re-allocate with them (the tight
            // buffer from ff_thread_get_buffer is released).
            ret = mpv_alloc_frame_buffer(&mut p.f, &a);
        }
    } else {
        // WM Image / Screen codecs allocate internal buffers with different
        // dimensions / colorspaces; ignore user-defined callbacks.
        let mut p = pic.borrow_mut();
        let a = s.avctx.borrow();
        p.f.width = a.width();
        p.f.height = a.height();
        p.f.format = a.pix_fmt();
        ret = avcodec_default_get_buffer2(&a, &mut p.f, 0);
        if ret >= 0 {
            ret = mpv_alloc_frame_buffer(&mut p.f, &a);
        }
    }
    if ret < 0 {
        ff_mpv_unref_picture(dst);
        return ret;
    }

    let ret = {
        let p = pic.borrow();
        let mut linesize = s.linesize;
        let mut uvlinesize = s.uvlinesize;
        let r = ff_mpv_pic_check_linesize(
            Some(&s.avctx.borrow().opts),
            &p.f,
            &mut linesize,
            &mut uvlinesize,
        );
        if r >= 0 {
            s.linesize = linesize;
            s.uvlinesize = uvlinesize;
        }
        r
    };
    if ret < 0 {
        ff_mpv_unref_picture(dst);
        return ret;
    }

    let ret = {
        let a = s.avctx.borrow();
        let mut p = pic.borrow_mut();
        ff_hwaccel_frame_priv_alloc(&a, &mut p.hwaccel_picture_private)
    };
    if ret < 0 {
        ff_mpv_unref_picture(dst);
        return ret;
    }

    debug_assert!(s.mb_width == s.buffer_pools.alloc_mb_width);
    debug_assert!(
        s.mb_height == s.buffer_pools.alloc_mb_height
            || ffalign(s.mb_height, 2) == s.buffer_pools.alloc_mb_height
    );
    debug_assert!(s.mb_stride == s.buffer_pools.alloc_mb_stride);
    let ret = {
        let a = s.avctx.borrow();
        ff_mpv_alloc_pic_accessories(
            &a,
            dst,
            &mut s.sc,
            &s.buffer_pools,
            s.mb_height,
        )
    };
    if ret < 0 {
        ff_mpv_unref_picture(dst);
        return ret;
    }
    0
}

/// `alloc_dummy_frame()` (`mpegvideo_dec.c`, static).
fn alloc_dummy_frame(s: &mut MpegEncContext, dst: &mut MPVWorkPicture) -> i32 {
    let ret = alloc_picture(s, dst, 1);
    if ret < 0 {
        return ret;
    }
    let pic = dst.ptr.as_ref().expect("picture");
    let mut p = pic.borrow_mut();
    p.dummy = 1;
    ff_thread_progress_report(&mut p.progress, INT_MAX);
    0
}

/// `color_frame()` (`mpegvideo_dec.c`, static).
fn color_frame(frame: &mut AVFrame, luma: i32) {
    let (h_chroma_shift, v_chroma_shift) =
        av_pix_fmt_get_chroma_sub_sample(frame.format).unwrap_or((1, 1));
    let height = frame.height as usize;
    let width = frame.width as usize;
    let ls = [
        frame.linesize[0] as usize,
        frame.linesize[1] as usize,
        frame.linesize[2] as usize,
    ];
    let has_chroma = frame.plane_exists(1);
    let (p0, p1, p2) = frame_planes_mut(frame);
    for i in 0..height {
        let off = i * ls[0];
        if off + width <= p0.len() {
            p0[off..off + width].fill(luma as u8);
        }
    }
    if !has_chroma {
        return;
    }
    let ch = av_ceil_rshift(height as i32, v_chroma_shift) as usize;
    let cw = av_ceil_rshift(width as i32, h_chroma_shift) as usize;
    for i in 0..ch {
        let off1 = i * ls[1];
        if off1 + cw <= p1.len() {
            p1[off1..off1 + cw].fill(0x80);
        }
        let off2 = i * ls[2];
        if off2 + cw <= p2.len() {
            p2[off2..off2 + cw].fill(0x80);
        }
    }
}

/// `ff_mpv_alloc_dummy_frames()` (`mpegvideo_dec.c`).
pub fn ff_mpv_alloc_dummy_frames(s: &mut MpegEncContext) -> i32 {
    debug_assert!(s.last_pic.ptr.is_none() || s.last_pic.ptr.as_ref().unwrap().borrow().f.buf[0].is_some());
    debug_assert!(s.next_pic.ptr.is_none() || s.next_pic.ptr.as_ref().unwrap().borrow().f.buf[0].is_some());

    if s.last_pic.ptr.is_none() && s.pict_type != AV_PICTURE_TYPE_I {
        {
            let avctx = s.avctx.borrow();
            if s.pict_type == AV_PICTURE_TYPE_B && s.next_pic.ptr.is_some() {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_DEBUG,
                    "allocating dummy last picture for B frame\n",
                );
            } else if s.codec_id != AV_CODEC_ID_H261
                && (s.picture_structure == PICT_FRAME || s.first_field != 0)
            {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_ERROR,
                    "warning: first frame is no keyframe\n",
                );
            }
        }
        // Allocate a dummy frame.
        let mut dst = std::mem::take(&mut s.last_pic);
        let ret = alloc_dummy_frame(s, &mut dst);
        s.last_pic = dst;
        if ret < 0 {
            return ret;
        }
        let hwaccel = s.avctx.borrow().option_int("hwaccel") != 0;
        if !hwaccel {
            let luma_val = if s.codec_id == AV_CODEC_ID_FLV1 || s.codec_id == AV_CODEC_ID_H263 {
                16
            } else {
                0x80
            };
            let pic = s.last_pic.ptr.as_ref().expect("picture");
            let mut p = pic.borrow_mut();
            color_frame(&mut p.f, luma_val);
        }
    }
    if s.next_pic.ptr.is_none() && s.pict_type == AV_PICTURE_TYPE_B {
        let mut dst = std::mem::take(&mut s.next_pic);
        let ret = alloc_dummy_frame(s, &mut dst);
        s.next_pic = dst;
        if ret < 0 {
            return ret;
        }
    }

    debug_assert!(
        s.pict_type == AV_PICTURE_TYPE_I
            || (s.last_pic.ptr.is_some()
                && s.last_pic.ptr.as_ref().unwrap().borrow().f.buf[0].is_some())
    );
    0
}

/// `ff_mpv_frame_start()` (`mpegvideo_dec.c`).
pub fn ff_mpv_frame_start(s: &mut MpegEncContext, avctx: Rc<RefCell<AVCodecContext>>) -> i32 {
    s.mb_skipped = 0;

    if ff_thread_can_start_frame(&avctx.borrow()) == 0 {
        av_log(
            Some(&avctx.borrow().opts),
            AV_LOG_ERROR,
            "Attempt to start a frame outside SETUP state\n",
        );
        return rustmpeg_util::AVERROR_BUG;
    }

    ff_mpv_unref_picture(&mut s.cur_pic);
    let reference = (s.pict_type != AV_PICTURE_TYPE_B && s.droppable == 0) as i32;
    let mut dst = std::mem::take(&mut s.cur_pic);
    let mut ret = alloc_picture(s, &mut dst, reference);
    s.cur_pic = dst;
    if ret < 0 {
        return ret;
    }

    {
        let pic = s.cur_pic.ptr.as_ref().expect("picture");
        let mut p = pic.borrow_mut();
        p.f.flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST * (s.top_field_first != 0) as i32;
        p.f.flags |= AV_FRAME_FLAG_INTERLACED
            * ((s.progressive_frame == 0 && s.progressive_sequence == 0) as i32);
        p.field_picture = (s.picture_structure != PICT_FRAME) as i32;
        p.f.pict_type = s.pict_type;
        if s.pict_type == AV_PICTURE_TYPE_I {
            p.f.flags |= AV_FRAME_FLAG_KEY;
        } else {
            p.f.flags &= !AV_FRAME_FLAG_KEY;
        }
    }

    if s.pict_type != AV_PICTURE_TYPE_B {
        let next = s.next_pic.ptr.clone();
        ff_mpv_workpic_from_pic(&mut s.last_pic, next.as_ref());
        if s.droppable == 0 {
            let cur = s.cur_pic.ptr.clone();
            ff_mpv_workpic_from_pic(&mut s.next_pic, cur.as_ref());
        }
    }

    ret = ff_mpv_alloc_dummy_frames(s);
    if ret < 0 {
        return ret;
    }

    if s.debug() & FF_DEBUG_NOMC != 0 {
        let pic = s.cur_pic.ptr.as_ref().expect("picture");
        let mut p = pic.borrow_mut();
        color_frame(&mut p.f, 0x80);
    }
    0
}

/// `ff_mpv_frame_end()` (`mpegvideo_dec.c`).
pub fn ff_mpv_frame_end(s: &mut MpegEncContext) {
    emms_c();
    if s.cur_pic.reference != 0 {
        let pic = s.cur_pic.ptr.as_ref().expect("picture");
        let mut p = pic.borrow_mut();
        ff_thread_progress_report(&mut p.progress, INT_MAX);
    }
}

/// `ff_print_debug_info()` (`mpegvideo_dec.c`).
pub fn ff_print_debug_info(s: &MpegEncContext, p: &MPVPicture, pict: &mut AVFrame) {
    let mb_type = &p.mb_type_base[p.mb_type..];
    let qscale_table = &p.qscale_table_base[p.qscale_table..];
    ff_print_debug_info2(
        &s.avctx.borrow(),
        pict,
        mb_type,
        qscale_table,
        &p.motion_val_base[0][p.motion_val[0]..],
        &p.motion_val_base[1][p.motion_val[1]..],
        p.mb_width,
        p.mb_height,
        p.mb_stride,
        s.quarter_sample,
    );
}

/// `ff_mpv_export_qp_table()` (`mpegvideo_dec.c`).
pub fn ff_mpv_export_qp_table(
    s: &MpegEncContext,
    f: &mut AVFrame,
    p: &MPVPicture,
    qp_type: i32,
) -> i32 {
    let mult: i32 = if qp_type == FF_MPV_QSCALE_TYPE_MPEG1 { 2 } else { 1 };
    let nb_mb: u32 = (p.mb_height * p.mb_width) as u32;

    if s.export_side_data() & AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS == 0 {
        return 0;
    }

    let sd = av_video_enc_params_create_side_data(
        f,
        video_enc_params_type::MPEG2,
        nb_mb,
    );
    let Some(sd) = sd else {
        return -12; // AVERROR(ENOMEM)
    };

    // Write each block through the byte buffer (the local
    // av_video_enc_params_block returns a copy; the C fills the block in
    // place).  av_set_video_enc_params_block is the in-place write.
    let data = sd.buf.make_mut();
    for y in 0..p.mb_height as u32 {
        for x in 0..p.mb_width as u32 {
            let block_idx = y * p.mb_width as u32 + x;
            let mb_xy = (y as i32 * p.mb_stride + x as i32) as usize;
            let b = AVVideoBlockParams {
                src_x: x as i32 * 16,
                src_y: y as i32 * 16,
                w: 16,
                h: 16,
                delta_qp: p.qscale_table_base[p.qscale_table + mb_xy] as i32 * mult,
            };
            if av_video_enc_params_block(data, block_idx).is_some() {
                av_set_video_enc_params_block(data, block_idx, &b);
            }
        }
    }
    0
}

/// `ff_mpeg_draw_horiz_band()` (`mpegvideo_dec.c`).
pub fn ff_mpeg_draw_horiz_band(s: &mut MpegEncContext, y: i32, h: i32) {
    let Some(draw) = s.draw_horiz_band else {
        return;
    };
    let cur = s.cur_pic.ptr.as_ref().expect("picture");
    let last = s.last_pic.ptr.clone();
    let avctx = s.avctx.borrow();
    let cb = cur.borrow();
    let lb = last.as_ref().map(|p| p.borrow());
    let last_f: Option<&AVFrame> = lb.as_ref().map(|p| &p.f);
    ff_draw_horiz_band(
        &avctx,
        &cb.f,
        last_f,
        y,
        h,
        s.picture_structure,
        s.first_field,
        s.low_delay,
        draw,
    );
}

/// `ff_mpeg_flush()` (`mpegvideo_dec.c`).
///
/// Rust adaptation: takes the `MpegEncContext` directly.
pub fn ff_mpeg_flush(s: &mut MpegEncContext) {
    ff_mpv_unref_picture(&mut s.cur_pic);
    ff_mpv_unref_picture(&mut s.last_pic);
    ff_mpv_unref_picture(&mut s.next_pic);
    s.mb_x = 0;
    s.mb_y = 0;
    s.pp_time = 0;
}

// ============================================================================
// Plane access helpers (safe-Rust replacement for C plane pointers)
// ============================================================================

/// The three plane slices, each starting at its `data_offset` (the visible
/// origin).  Supports both the per-plane-buffer layout (`buf[i]`, used by the
/// mpegvideo bordered allocator) and the single-allocation layout (`buf[0]`,
/// used by `av_frame_get_buffer`).  Missing planes yield empty slices.
fn frame_planes_mut(f: &mut AVFrame) -> (&mut [u8], &mut [u8], &mut [u8]) {
    if f.buf[1].is_some() || f.buf[2].is_some() {
        // Per-plane buffers: slice each at its data_offset.
        let AVFrame { buf, data_offset, .. } = f;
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

/// Immutable variant of [`frame_planes_mut`].
fn frame_planes(f: &AVFrame) -> (&[u8], &[u8], &[u8]) {
    if f.buf[1].is_some() || f.buf[2].is_some() {
        let d0 = f.data_offset[0];
        let d1 = f.data_offset[1];
        let d2 = f.data_offset[2];
        let p0 = f.buf[0].as_ref().map(|b| {
            let d = b.as_slice();
            let o = d0.min(d.len());
            &d[o..]
        });
        let p1 = f.buf[1].as_ref().map(|b| {
            let d = b.as_slice();
            let o = d1.min(d.len());
            &d[o..]
        });
        let p2 = f.buf[2].as_ref().map(|b| {
            let d = b.as_slice();
            let o = d2.min(d.len());
            &d[o..]
        });
        return (p0.unwrap_or(&[]), p1.unwrap_or(&[]), p2.unwrap_or(&[]));
    }
    let Some(buf) = f.buf[0].as_ref() else {
        return (&[], &[], &[]);
    };
    let data = buf.as_slice();
    let len = data.len();
    let d0 = f.data_offset[0].min(len);
    let d1 = if f.plane_exists(1) {
        f.data_offset[1].min(len)
    } else {
        len
    }
    .max(d0);
    let d2 = if f.plane_exists(2) {
        f.data_offset[2].min(len)
    } else {
        len
    }
    .max(d1);
    let (a, rest) = data.split_at(d1);
    let (b, c) = rest.split_at(d2 - d1);
    (&a[d0..], b, c)
}

/// Reference picture selector for the motion functions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RefPic {
    Last,
    Next,
    Cur,
}

impl MpegEncContext {
    /// Clone the `PicRef` handle for `which`.
    fn ref_handle(&self, which: RefPic) -> Option<PicRef> {
        match which {
            RefPic::Last => self.last_pic.ptr.clone(),
            RefPic::Next => self.next_pic.ptr.clone(),
            RefPic::Cur => self.cur_pic.ptr.clone(),
        }
    }

}

// ============================================================================
// mpegvideo_dec.c — lowres motion compensation
//
// Safe-Rust plane model: the reference picture is passed as a slice starting
// at the plane origin (so `emulated_edge_mc` can use absolute coordinates);
// the destination is the current plane slice plus a byte offset.  The C
// advances raw pointers; here the offsets are adjusted instead.
// ============================================================================

/// Bounds-checked slice at a (possibly negative) byte offset.
#[inline]
fn slice_at<'a>(p: &'a [u8], off: isize) -> &'a [u8] {
    let o = off.max(0) as usize;
    if o <= p.len() {
        &p[o..]
    } else {
        &[]
    }
}

/// `hpel_motion_lowres()` (`mpegvideo_dec.c`, static).
#[allow(clippy::too_many_arguments)]
fn hpel_motion_lowres(
    s: &mut MpegEncContext,
    dest: &mut [u8],
    dest_off: usize,
    refp: &[u8],
    field_based: i32,
    field_select: i32,
    src_x: i32,
    src_y: i32,
    width: i32,
    height: i32,
    stride: isize,
    h_edge_pos: i32,
    v_edge_pos: i32,
    w: i32,
    h: i32,
    pix_op: &[H264ChromaMcFunc; 4],
    motion_x: i32,
    motion_y: i32,
) -> i32 {
    let _ = (width, height);
    let lowres = s.lowres();
    let op_index = lowres;
    let s_mask = (2 << lowres) - 1;
    let linesize = s.linesize;
    let quarter_sample = s.quarter_sample;
    let emu_fn = s.vdsp.emulated_edge_mc;

    debug_assert!(op_index <= 3);

    let mut motion_x = motion_x;
    let mut motion_y = motion_y;
    if quarter_sample != 0 {
        motion_x /= 2;
        motion_y /= 2;
    }

    let mut sx = motion_x & s_mask;
    let mut sy = motion_y & s_mask;
    let mut src_x = src_x;
    let mut src_y = src_y;
    src_x += motion_x >> (lowres + 1);
    src_y += motion_y >> (lowres + 1);

    let h_edge = ffmax(h_edge_pos - (sx != 0) as i32 - w, 0);
    let v_edge = ffmax((v_edge_pos >> field_based) - (sy != 0) as i32 - h, 0);
    let out = (src_x as u32) > h_edge as u32 || (src_y as u32) > v_edge as u32;

    let mut emu = false;
    let mut src_off: isize = src_y as isize * stride + src_x as isize;
    if out {
        emu = true;
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (((h + 1) << field_based) as usize)
            .saturating_mul(stride.max(0) as usize)
            .saturating_add(w as usize)
            .saturating_add(64);
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(
            edge,
            refp,
            linesize,
            linesize,
            w + 1,
            (h + 1) << field_based,
            src_x,
            src_y * (1 << field_based),
            h_edge_pos,
            v_edge_pos,
        );
        src_off = 0;
    }

    sx = (sx << 2) >> lowres;
    sy = (sy << 2) >> lowres;
    let mut dest_off = dest_off;
    if field_select != 0 {
        dest_off = (dest_off as isize + linesize) as usize;
    }
    let op = pix_op[op_index as usize];
    let d = if dest_off <= dest.len() {
        &mut dest[dest_off..]
    } else {
        &mut []
    };
    if emu {
        let edge = &s.sc.edge_emu_buffer;
        op(d, &edge[src_off.max(0) as usize..], stride, h, sx, sy);
    } else {
        op(d, slice_at(refp, src_off), stride, h, sx, sy);
    }
    emu as i32
}

/// `mpeg_motion_lowres()` (`mpegvideo_dec.c`, static).
#[allow(clippy::too_many_arguments)]
fn mpeg_motion_lowres(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    field_based: i32,
    bottom_field: i32,
    field_select: i32,
    refp: [&[u8]; 3],
    pix_op: &[H264ChromaMcFunc; 4],
    motion_x: i32,
    motion_y: i32,
    h: i32,
    mb_y: i32,
) {
    let lowres = s.lowres();
    let op_index = lowres - 1 + s.chroma_x_shift;
    let block_s = 8 >> lowres;
    let s_mask = (2 << lowres) - 1;
    let h_edge_pos = s.h_edge_pos >> lowres;
    let v_edge_pos = s.v_edge_pos >> lowres;
    let hc = if s.chroma_y_shift != 0 {
        (h + 1 - bottom_field) >> 1
    } else {
        h
    };
    let linesize = s.cur_pic.linesize[0] << field_based;
    let uvlinesize = s.cur_pic.linesize[1] << field_based;
    let slinesize = s.linesize;
    let suvlinesize = s.uvlinesize;
    let mb_x = s.mb_x;
    let out_format = s.out_format;
    let chroma_x_shift = s.chroma_x_shift;
    let chroma_y_shift = s.chroma_y_shift;
    let workaround_bugs = s.workaround_bugs;
    let gray = s.gray();
    let quarter_sample = s.quarter_sample;
    let emu_fn = s.vdsp.emulated_edge_mc;

    debug_assert!(op_index <= 3);

    let mut motion_x = motion_x;
    let mut motion_y = motion_y;

    // FIXME obviously not perfect but qpel will not work in lowres anyway
    if quarter_sample != 0 {
        motion_x /= 2;
        motion_y /= 2;
    }

    if field_based != 0 {
        motion_y += (bottom_field - field_select) * ((1 << lowres) - 1);
    }

    let mut sx = motion_x & s_mask;
    let mut sy = motion_y & s_mask;
    let mut src_x = mb_x * 2 * block_s + (motion_x >> (lowres + 1));
    let mut src_y = (mb_y * 2 * block_s >> field_based) + (motion_y >> (lowres + 1));

    let (mut uvsx, mut uvsy, uvsrc_x, uvsrc_y);
    if out_format == FMT_H263 {
        uvsx = ((motion_x >> 1) & s_mask) | (sx & 1);
        uvsy = ((motion_y >> 1) & s_mask) | (sy & 1);
        uvsrc_x = src_x >> 1;
        uvsrc_y = src_y >> 1;
    } else if out_format == FMT_H261 {
        // even chroma mv's are full pel in H261
        let mx = motion_x / 4;
        let my = motion_y / 4;
        uvsx = (2 * mx) & s_mask;
        uvsy = (2 * my) & s_mask;
        uvsrc_x = mb_x * block_s + (mx >> lowres);
        uvsrc_y = mb_y * block_s + (my >> lowres);
    } else {
        if chroma_y_shift != 0 {
            let mx = motion_x / 2;
            let my = motion_y / 2;
            uvsx = mx & s_mask;
            uvsy = my & s_mask;
            uvsrc_x = mb_x * block_s + (mx >> (lowres + 1));
            uvsrc_y = (mb_y * block_s >> field_based) + (my >> (lowres + 1));
        } else if chroma_x_shift != 0 {
            // Chroma422
            let mx = motion_x / 2;
            uvsx = mx & s_mask;
            uvsy = motion_y & s_mask;
            uvsrc_y = src_y;
            uvsrc_x = mb_x * block_s + (mx >> (lowres + 1));
        } else {
            // Chroma444
            uvsx = motion_x & s_mask;
            uvsy = motion_y & s_mask;
            uvsrc_x = src_x;
            uvsrc_y = src_y;
        }
    }

    let h_edge = ffmax(h_edge_pos - (sx != 0) as i32 - 2 * block_s, 0);
    let v_edge = ffmax(
        (v_edge_pos >> field_based)
            - (sy != 0) as i32
            - ffmax(h, field_select + (hc << chroma_y_shift)),
        0,
    );
    let out = (src_x as u32) > h_edge as u32
        || uvsrc_y < 0
        || (src_y as u32) > v_edge as u32;

    let mut emu = false;
    let mut py_off: isize = src_y as isize * linesize + src_x as isize;
    let mut pcb_off: isize = uvsrc_y as isize * uvlinesize + uvsrc_x as isize;
    let mut pcr_off: isize = pcb_off;
    if out {
        emu = true;
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (18 * slinesize + 19 * suvlinesize).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(
            edge,
            refp[0],
            linesize >> field_based,
            linesize >> field_based,
            17,
            17 + field_based,
            src_x,
            src_y * (1 << field_based),
            h_edge_pos,
            v_edge_pos,
        );
        let ubuf_off = 18 * slinesize;
        let mut vbuf_off = ubuf_off + 10 * suvlinesize;
        if workaround_bugs & FF_BUG_IEDGE != 0 {
            vbuf_off -= suvlinesize;
        }
        if !gray {
            emu_fn(
                &mut edge[ubuf_off.max(0) as usize..],
                refp[1],
                uvlinesize >> field_based,
                uvlinesize >> field_based,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y * (1 << field_based),
                h_edge_pos >> 1,
                v_edge_pos >> 1,
            );
            emu_fn(
                &mut edge[vbuf_off.max(0) as usize..],
                refp[2],
                uvlinesize >> field_based,
                uvlinesize >> field_based,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y * (1 << field_based),
                h_edge_pos >> 1,
                v_edge_pos >> 1,
            );
        }
        py_off = 0;
        pcb_off = ubuf_off;
        pcr_off = vbuf_off;
    }

    let mut dy = dest_y_off;
    let mut dcb = dest_cb_off;
    let mut dcr = dest_cr_off;
    if bottom_field != 0 {
        dy = (dy as isize + slinesize) as usize;
        dcb = (dcb as isize + suvlinesize) as usize;
        dcr = (dcr as isize + suvlinesize) as usize;
    }
    if field_select != 0 {
        py_off += slinesize;
        pcb_off += suvlinesize;
        pcr_off += suvlinesize;
    }

    sx = (sx << 2) >> lowres;
    sy = (sy << 2) >> lowres;
    let op = pix_op[(lowres - 1) as usize];
    {
        let d = if dy <= dest_y.len() {
            &mut dest_y[dy..]
        } else {
            &mut []
        };
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            op(d, &edge[py_off.max(0) as usize..], linesize, h, sx, sy);
        } else {
            op(d, slice_at(refp[0], py_off), linesize, h, sx, sy);
        }
    }

    if !gray {
        uvsx = (uvsx << 2) >> lowres;
        uvsy = (uvsy << 2) >> lowres;
        if hc != 0 {
            let op = pix_op[op_index as usize];
            let dcb_s = if dcb <= dest_cb.len() {
                &mut dest_cb[dcb..]
            } else {
                &mut []
            };
            let dcr_s = if dcr <= dest_cr.len() {
                &mut dest_cr[dcr..]
            } else {
                &mut []
            };
            if emu {
                let edge = &s.sc.edge_emu_buffer;
                op(dcb_s, &edge[pcb_off.max(0) as usize..], uvlinesize, hc, uvsx, uvsy);
                op(dcr_s, &edge[pcr_off.max(0) as usize..], uvlinesize, hc, uvsx, uvsy);
            } else {
                op(dcb_s, slice_at(refp[1], pcb_off), uvlinesize, hc, uvsx, uvsy);
                op(dcr_s, slice_at(refp[2], pcr_off), uvlinesize, hc, uvsx, uvsy);
            }
        }
    }
}

/// `chroma_4mv_motion_lowres()` (`mpegvideo_dec.c`, static).
#[allow(clippy::too_many_arguments)]
fn chroma_4mv_motion_lowres(
    s: &mut MpegEncContext,
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_cb_off: usize,
    dest_cr_off: usize,
    ref_cb: &[u8],
    ref_cr: &[u8],
    pix_op: &[H264ChromaMcFunc; 4],
    mx: i32,
    my: i32,
) {
    let lowres = s.lowres();
    let op_index = lowres;
    let block_s = 8 >> lowres;
    let s_mask = (2 << lowres) - 1;
    let h_edge_pos = s.h_edge_pos >> (lowres + 1);
    let v_edge_pos = s.v_edge_pos >> (lowres + 1);
    let uvlinesize = s.uvlinesize;
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let quarter_sample = s.quarter_sample;
    let emu_fn = s.vdsp.emulated_edge_mc;

    debug_assert!(op_index <= 3);

    let mut mx = mx;
    let mut my = my;
    if quarter_sample != 0 {
        mx /= 2;
        my /= 2;
    }

    /* In case of 8X8, we construct a single chroma motion vector
       with a special rounding */
    mx = ff_h263_round_chroma(mx);
    my = ff_h263_round_chroma(my);

    let mut sx = mx & s_mask;
    let mut sy = my & s_mask;
    let src_x = mb_x * block_s + (mx >> (lowres + 1));
    let src_y = mb_y * block_s + (my >> (lowres + 1));

    let offset: isize = src_y as isize * uvlinesize + src_x as isize;
    let h_edge = ffmax(h_edge_pos - (sx != 0) as i32 - block_s, 0);
    let v_edge = ffmax(v_edge_pos - (sy != 0) as i32 - block_s, 0);
    let out = (src_x as u32) > h_edge as u32 || (src_y as u32) > v_edge as u32;

    sx = (sx << 2) >> lowres;
    sy = (sy << 2) >> lowres;
    let op = pix_op[op_index as usize];
    let dcb = if dest_cb_off <= dest_cb.len() {
        &mut dest_cb[dest_cb_off..]
    } else {
        &mut []
    };
    let dcr = if dest_cr_off <= dest_cr.len() {
        &mut dest_cr[dest_cr_off..]
    } else {
        &mut []
    };
    if out {
        // C reuses edge_emu_buffer for cb then cr (the cb op runs in between).
        let need = (9 * uvlinesize + 9 + 64).max(0) as usize;
        {
            let edge = &mut s.sc.edge_emu_buffer;
            if edge.len() < need {
                edge.resize(need, 0);
            }
            emu_fn(edge, ref_cb, uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos, v_edge_pos);
        }
        {
            let edge = &s.sc.edge_emu_buffer;
            op(dcb, &edge[0..], uvlinesize, block_s, sx, sy);
        }
        {
            let edge = &mut s.sc.edge_emu_buffer;
            emu_fn(edge, ref_cr, uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos, v_edge_pos);
        }
        {
            let edge = &s.sc.edge_emu_buffer;
            op(dcr, &edge[0..], uvlinesize, block_s, sx, sy);
        }
    } else {
        op(dcb, slice_at(ref_cb, offset), uvlinesize, block_s, sx, sy);
        op(dcr, slice_at(ref_cr, offset), uvlinesize, block_s, sx, sy);
    }
}

/// `MPV_motion_lowres()` (`mpegvideo_dec.c`, static).
fn mpv_motion_lowres(
    s: &mut MpegEncContext,
    mut dest_y_off: usize,
    mut dest_cb_off: usize,
    mut dest_cr_off: usize,
    dir: i32,
    mut ref_which: RefPic,
    pix_op: [H264ChromaMcFunc; 4],
) {
    let lowres = s.lowres();
    let block_s = 8 >> lowres;
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let mv_type = s.mv_type;
    let picture_structure = s.picture_structure;
    let pict_type = s.pict_type;
    let first_field = s.first_field;
    let gray = s.gray();
    let linesize = s.linesize;
    let uvlinesize = s.uvlinesize;
    let chroma_y_shift = s.chroma_y_shift;
    let width = s.width;
    let height = s.height;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let avg_op = s.h264chroma.avg_h264_chroma_pixels_tab;

    let cur_handle = s.cur_pic.ptr.clone().expect("cur_pic");
    let mut cur_b = cur_handle.borrow_mut();
    let (cur0, cur1, cur2) = frame_planes_mut(&mut cur_b.f);

    match mv_type {
        MV_TYPE_16X16 => {
            let mvx = s.mv[dir as usize][0][0];
            let mvy = s.mv[dir as usize][0][1];
            let h = s.ref_handle(ref_which).expect("ref_pic");
            let rb = h.borrow();
            let (p0, p1, p2) = frame_planes(&rb.f);
            mpeg_motion_lowres(
                s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                0, 0, 0, [p0, p1, p2], &pix_op, mvx, mvy, 2 * block_s, mb_y,
            );
        }
        MV_TYPE_8X8 => {
            let mut mx = 0i32;
            let mut my = 0i32;
            for i in 0..4 {
                let mvx = s.mv[dir as usize][i][0];
                let mvy = s.mv[dir as usize][i][1];
                let doff = dest_y_off
                    + ((i & 1) + (i >> 1) * linesize as usize) * block_s as usize;
                let h = s.ref_handle(ref_which).expect("ref_pic");
                let rb = h.borrow();
                let (p0, _, _) = frame_planes(&rb.f);
                hpel_motion_lowres(
                    s, cur0, doff, p0, 0, 0,
                    (2 * mb_x + (i as i32 & 1)) * block_s,
                    (2 * mb_y + (i as i32 >> 1)) * block_s,
                    width, height, linesize,
                    h_edge_pos >> lowres, v_edge_pos >> lowres,
                    block_s, block_s, &pix_op, mvx, mvy,
                );
                mx += s.mv[dir as usize][i][0];
                my += s.mv[dir as usize][i][1];
            }
            if !gray {
                let h = s.ref_handle(ref_which).expect("ref_pic");
                let rb = h.borrow();
                let (_, p1, p2) = frame_planes(&rb.f);
                chroma_4mv_motion_lowres(
                    s, cur1, cur2, dest_cb_off, dest_cr_off, p1, p2, &pix_op, mx, my,
                );
            }
        }
        MV_TYPE_FIELD => {
            if picture_structure == PICT_FRAME {
                let mvx0 = s.mv[dir as usize][0][0];
                let mvy0 = s.mv[dir as usize][0][1];
                let fs0 = s.field_select[dir as usize][0];
                {
                    let h = s.ref_handle(ref_which).expect("ref_pic");
                    let rb = h.borrow();
                    let (p0, p1, p2) = frame_planes(&rb.f);
                    mpeg_motion_lowres(
                        s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                        1, 0, fs0, [p0, p1, p2], &pix_op, mvx0, mvy0, block_s, mb_y,
                    );
                }
                let mvx1 = s.mv[dir as usize][1][0];
                let mvy1 = s.mv[dir as usize][1][1];
                let fs1 = s.field_select[dir as usize][1];
                {
                    let h = s.ref_handle(ref_which).expect("ref_pic");
                    let rb = h.borrow();
                    let (p0, p1, p2) = frame_planes(&rb.f);
                    mpeg_motion_lowres(
                        s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                        1, 1, fs1, [p0, p1, p2], &pix_op, mvx1, mvy1, block_s, mb_y,
                    );
                }
            } else {
                if picture_structure != s.field_select[dir as usize][0] + 1
                    && pict_type != AV_PICTURE_TYPE_B
                    && first_field == 0
                {
                    ref_which = RefPic::Cur;
                }
                let mvx = s.mv[dir as usize][0][0];
                let mvy = s.mv[dir as usize][0][1];
                let fs = s.field_select[dir as usize][0];
                let h = s.ref_handle(ref_which).expect("ref_pic");
                let rb = h.borrow();
                let (p0, p1, p2) = frame_planes(&rb.f);
                mpeg_motion_lowres(
                    s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                    0, 0, fs, [p0, p1, p2], &pix_op, mvx, mvy, 2 * block_s, mb_y >> 1,
                );
            }
        }
        MV_TYPE_16X8 => {
            for i in 0..2 {
                let mut r2 = ref_which;
                if !(picture_structure == s.field_select[dir as usize][i] + 1
                    || pict_type == AV_PICTURE_TYPE_B
                    || first_field != 0)
                {
                    r2 = RefPic::Cur;
                }
                let mvx = s.mv[dir as usize][i][0];
                let mvy = s.mv[dir as usize][i][1] + 2 * block_s * i as i32;
                let fs = s.field_select[dir as usize][i];
                let h = s.ref_handle(r2).expect("ref_pic");
                let rb = h.borrow();
                let (p0, p1, p2) = frame_planes(&rb.f);
                mpeg_motion_lowres(
                    s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                    0, 0, fs, [p0, p1, p2], &pix_op, mvx, mvy, block_s, mb_y >> 1,
                );
                dest_y_off += (2 * block_s as isize * linesize) as usize;
                let dc = ((2 * block_s >> chroma_y_shift) as isize * uvlinesize) as usize;
                dest_cb_off += dc;
                dest_cr_off += dc;
            }
        }
        MV_TYPE_DMV => {
            if picture_structure == PICT_FRAME {
                let mut op = pix_op;
                for i in 0..2 {
                    for j in 0..2 {
                        let mvx = s.mv[dir as usize][2 * i + j][0];
                        let mvy = s.mv[dir as usize][2 * i + j][1];
                        let h = s.ref_handle(ref_which).expect("ref_pic");
                        let rb = h.borrow();
                        let (p0, p1, p2) = frame_planes(&rb.f);
                        mpeg_motion_lowres(
                            s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                            1, j as i32, (j ^ i) as i32, [p0, p1, p2], &op, mvx, mvy, block_s, mb_y,
                        );
                    }
                    op = avg_op;
                }
            } else {
                let mut op = pix_op;
                for i in 0..2 {
                    let mvx = s.mv[dir as usize][2 * i][0];
                    let mvy = s.mv[dir as usize][2 * i][1];
                    {
                        let h = s.ref_handle(ref_which).expect("ref_pic");
                        let rb = h.borrow();
                        let (p0, p1, p2) = frame_planes(&rb.f);
                        mpeg_motion_lowres(
                            s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
                            0, 0, (picture_structure != i as i32 + 1) as i32, [p0, p1, p2], &op,
                            mvx, mvy, 2 * block_s, mb_y >> 1,
                        );
                    }
                    // after put we make avg of the same block
                    op = avg_op;
                    // opposite parity is always in the same frame if this is second field
                    if first_field == 0 {
                        ref_which = RefPic::Cur;
                    }
                }
            }
        }
        _ => {
            // av_unreachable("No other mpegvideo MV types exist")
            unreachable!("No other mpegvideo MV types exist")
        }
    }
}


/// `lowest_referenced_row()` (`mpegvideo_dec.c`, static).
fn lowest_referenced_row(s: &MpegEncContext, dir: i32) -> i32 {
    let mut my_max = i32::MIN;
    let mut my_min = i32::MAX;
    let qpel_shift = (s.quarter_sample == 0) as i32;
    let mvs: i32;

    if s.picture_structure != PICT_FRAME || s.mcsel != 0 {
        return s.mb_height - 1;
    }

    match s.mv_type {
        MV_TYPE_16X16 => mvs = 1,
        MV_TYPE_16X8 => mvs = 2,
        MV_TYPE_8X8 => mvs = 4,
        _ => return s.mb_height - 1,
    }

    for i in 0..mvs as usize {
        let my = s.mv[dir as usize][i][1];
        my_max = ffmax(my_max, my);
        my_min = ffmin(my_min, my);
    }

    let off = ((ffmax(-my_min, my_max) << qpel_shift) + 63) >> 6;
    rustmpeg_util::av_clip(s.mb_y + off, 0, s.mb_height - 1)
}

// ============================================================================
// mpegvideo_dec.c — DCT add/put + macroblock reconstruction
// ============================================================================

/// `add_dct()` (`mpegvideo_dec.c`, static inline).
fn add_dct(s: &MpegEncContext, block: &[[i16; 64]; 12], i: usize, dest: &mut [u8], line_size: isize) {
    if s.block_last_index[i] >= 0 {
        let idct_add = s.idsp.idct_add;
        let b = block[i].clone();
        let mut b = b;
        idct_add(dest, line_size, &mut b);
    }
}

/// `put_dct()` (`mpegvideo_dec.c`, static inline).
fn put_dct(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    i: i32,
    dest: &mut [u8],
    line_size: isize,
    qscale: i32,
) {
    let f = s.dct_unquantize_intra.expect("dct_unquantize_intra");
    f(s, block, i, qscale);
    let idct_put = s.idsp.idct_put;
    idct_put(dest, line_size, block);
}

/// `add_dequant_dct()` (`mpegvideo_dec.c`, static inline).
fn add_dequant_dct(
    s: &MpegEncContext,
    block: &[[i16; 64]; 12],
    i: usize,
    dest: &mut [u8],
    line_size: isize,
    qscale: i32,
) {
    if s.block_last_index[i] >= 0 {
        let f = s.dct_unquantize_inter.expect("dct_unquantize_inter");
        let mut b = block[i].clone();
        f(s, &mut b, i as i32, qscale);
        let idct_add = s.idsp.idct_add;
        idct_add(dest, line_size, &mut b);
    }
}

/// `debug_dct_coeffs()` (`mpegvideo_dec.c`, static).
fn debug_dct_coeffs(s: &MpegEncContext, block: &[[i16; 64]; 12]) {
    let avctx = s.avctx.borrow();
    let perm = &s.idsp.idct_permutation;
    av_log(
        Some(&avctx.opts),
        AV_LOG_DEBUG,
        &format!("DCT coeffs of MB at {}x{}:\n", s.mb_x, s.mb_y),
    );
    for i in 0..6 {
        let mut line = String::new();
        for j in 0..64 {
            line.push_str(&format!("{:5}", block[i][perm[j] as usize]));
        }
        line.push('\n');
        av_log(Some(&avctx.opts), AV_LOG_DEBUG, &line);
    }
}

/// `mpv_reconstruct_mb_internal()` (`mpegvideo_dec.c`, static).
#[allow(clippy::too_many_arguments)]
fn mpv_reconstruct_mb_internal(
    s: &mut MpegEncContext,
    block: &mut [[i16; 64]; 12],
    lowres_flag: i32,
    is_mpeg12: i32,
) {
    let dest_y_off = s.dest[0];
    let dest_cb_off = s.dest[1];
    let dest_cr_off = s.dest[2];
    let linesize = s.cur_pic.linesize[0]; // not s->linesize (wrong for field pics)
    let uvlinesize = s.cur_pic.linesize[1];
    let block_size = if lowres_flag != 0 { 8 >> s.lowres() } else { 8 };

    let mut dct_linesize = linesize << s.interlaced_dct;
    let mut dct_offset = if s.interlaced_dct != 0 {
        linesize
    } else {
        linesize * block_size
    };

    let mb_intra = s.mb_intra != 0;
    let gray = s.gray();
    let pict_type = s.pict_type;
    let no_rounding = s.no_rounding;
    let chroma_y_shift = s.chroma_y_shift;
    let chroma_x_shift = s.chroma_x_shift;
    let qscale = s.qscale;
    let chroma_qscale = s.chroma_qscale;
    let interlaced_dct = s.interlaced_dct;
    let codec_id = s.codec_id;

    if !mb_intra {
        /* motion handling */
        if HAVE_THREADS && is_mpeg12 != DEFINITELY_MPEG12_H261
            && s.active_thread_type() & FF_THREAD_FRAME != 0
        {
            if s.mv_dir & MV_DIR_FORWARD != 0 {
                let row = lowest_referenced_row(s, 0);
                let pic = s.last_pic.ptr.as_ref().expect("last_pic");
                let mut p = pic.borrow_mut();
                ff_thread_progress_await(&p.progress, row);
            }
            if s.mv_dir & MV_DIR_BACKWARD != 0 {
                let row = lowest_referenced_row(s, 1);
                let pic = s.next_pic.ptr.as_ref().expect("next_pic");
                let mut p = pic.borrow_mut();
                ff_thread_progress_await(&p.progress, row);
            }
        }

        if lowres_flag != 0 {
            let put_op = s.h264chroma.put_h264_chroma_pixels_tab;
            let mut op_pix = put_op;
            if s.mv_dir & MV_DIR_FORWARD != 0 {
                mpv_motion_lowres(s, dest_y_off, dest_cb_off, dest_cr_off, 0, RefPic::Last, op_pix);
                op_pix = s.h264chroma.avg_h264_chroma_pixels_tab;
            }
            if s.mv_dir & MV_DIR_BACKWARD != 0 {
                mpv_motion_lowres(s, dest_y_off, dest_cb_off, dest_cr_off, 1, RefPic::Next, op_pix);
            }
        } else {
            let op_pix: [[OpPixelsFunc; 4]; 4];
            let op_qpix: [[QpelMcFunc; 16]; 2];
            if is_mpeg12 == DEFINITELY_MPEG12_H261 || no_rounding == 0 || pict_type == AV_PICTURE_TYPE_B {
                op_pix = s.hdsp.put_pixels_tab;
                op_qpix = s.qdsp.put_qpel_pixels_tab;
            } else {
                op_pix = no_rnd_table(&s.hdsp);
                op_qpix = s.qdsp.put_no_rnd_qpel_pixels_tab;
            }
            let mut op_pix = op_pix;
            let mut op_qpix = op_qpix;
            if s.mv_dir & MV_DIR_FORWARD != 0 {
                ff_mpv_motion(s, dest_y_off, dest_cb_off, dest_cr_off, 0, RefPic::Last, op_pix, op_qpix);
                op_pix = s.hdsp.avg_pixels_tab;
                op_qpix = s.qdsp.avg_qpel_pixels_tab;
            }
            if s.mv_dir & MV_DIR_BACKWARD != 0 {
                ff_mpv_motion(s, dest_y_off, dest_cb_off, dest_cr_off, 1, RefPic::Next, op_pix, op_qpix);
            }
        }

        /* skip dequant / idct if we are really late ;) */
        let skip_idct = s.skip_idct();
        if skip_idct != 0 {
            if (skip_idct >= AVDISCARD_NONREF && pict_type == AV_PICTURE_TYPE_B)
                || (skip_idct >= AVDISCARD_NONKEY && pict_type != AV_PICTURE_TYPE_I)
                || skip_idct >= AVDISCARD_ALL
            {
                return;
            }
        }

        /* add dct residue */
        if is_mpeg12 != DEFINITELY_MPEG12_H261 && s.dct_unquantize_inter.is_some() {
            // H.263, H.263+, H.263I, FLV, RV10, RV20 and MPEG-4 with MPEG-2 quantization
            let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
            let mut c = cur.borrow_mut();
            let (p0, p1, p2) = frame_planes_mut(&mut c.f);
            let ls = dct_linesize;
            let off = dct_offset;
            add_dequant_dct(s, block, 0, &mut p0[dest_y_off..], ls, qscale);
            add_dequant_dct(s, block, 1, &mut p0[dest_y_off + block_size as usize..], ls, qscale);
            add_dequant_dct(s, block, 2, &mut p0[dest_y_off + off as usize..], ls, qscale);
            add_dequant_dct(s, block, 3, &mut p0[dest_y_off + off as usize + block_size as usize..], ls, qscale);
            if !gray {
                debug_assert!(chroma_y_shift != 0);
                add_dequant_dct(s, block, 4, &mut p1[dest_cb_off..], uvlinesize, chroma_qscale);
                add_dequant_dct(s, block, 5, &mut p2[dest_cr_off..], uvlinesize, chroma_qscale);
            }
        } else if is_mpeg12 == DEFINITELY_MPEG12_H261
            || lowres_flag != 0
            || codec_id != AV_CODEC_ID_WMV2
        {
            // H.261, MPEG-1, MPEG-2, MPEG-4 with H.263 quantization,
            // MSMP4V1-3 and WMV1.
            let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
            let mut c = cur.borrow_mut();
            let (p0, p1, p2) = frame_planes_mut(&mut c.f);
            let ls = dct_linesize;
            let off = dct_offset;
            add_dct(s, block, 0, &mut p0[dest_y_off..], ls);
            add_dct(s, block, 1, &mut p0[dest_y_off + block_size as usize..], ls);
            add_dct(s, block, 2, &mut p0[dest_y_off + off as usize..], ls);
            add_dct(s, block, 3, &mut p0[dest_y_off + off as usize + block_size as usize..], ls);
            if !gray {
                if chroma_y_shift != 0 {
                    // Chroma420
                    add_dct(s, block, 4, &mut p1[dest_cb_off..], uvlinesize);
                    add_dct(s, block, 5, &mut p2[dest_cr_off..], uvlinesize);
                } else {
                    // chroma422
                    dct_linesize = uvlinesize << interlaced_dct;
                    dct_offset = if interlaced_dct != 0 {
                        uvlinesize
                    } else {
                        uvlinesize * block_size
                    };
                    let ls = dct_linesize;
                    let off = dct_offset;
                    add_dct(s, block, 4, &mut p1[dest_cb_off..], ls);
                    add_dct(s, block, 5, &mut p2[dest_cr_off..], ls);
                    add_dct(s, block, 6, &mut p1[dest_cb_off + off as usize..], ls);
                    add_dct(s, block, 7, &mut p2[dest_cr_off + off as usize..], ls);
                    if chroma_x_shift == 0 {
                        // Chroma444
                        add_dct(s, block, 8, &mut p1[dest_cb_off + block_size as usize..], ls);
                        add_dct(s, block, 9, &mut p2[dest_cr_off + block_size as usize..], ls);
                        add_dct(s, block, 10, &mut p1[dest_cb_off + block_size as usize + off as usize..], ls);
                        add_dct(s, block, 11, &mut p2[dest_cr_off + block_size as usize + off as usize..], ls);
                    }
                }
            } // fi gray
        } else if CONFIG_WMV2_DECODER {
            // Clone the handle: ff_wmv2_add_mb takes &mut s while the plane
            // slices borrow the picture.
            let cur = s.cur_pic.ptr.clone().expect("cur_pic");
            let mut c = cur.borrow_mut();
            let (p0, p1, p2) = frame_planes_mut(&mut c.f);
            ff_wmv2_add_mb(
                s,
                block,
                &mut p0[dest_y_off..],
                &mut p1[dest_cb_off..],
                &mut p2[dest_cr_off..],
            );
        }
    } else {
        /* Only MPEG-4 Simple Studio Profile is supported in > 8-bit mode. */
        if is_mpeg12 != DEFINITELY_MPEG12_H261
            && CONFIG_MPEG4_DECODER
            && s.bits_per_raw_sample() > 8
        {
            ff_mpeg4_decode_studio(
                s, dest_y_off, dest_cb_off, dest_cr_off, block_size as i32,
                uvlinesize as i32, dct_linesize as i32, dct_offset as i32,
            );
        } else if !(if is_mpeg12 == MAY_BE_MPEG12_H261 {
            s.out_format <= FMT_H261
        } else {
            is_mpeg12 != 0
        }) {
            /* dct only in intra block */
            let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
            let mut c = cur.borrow_mut();
            let (p0, p1, p2) = frame_planes_mut(&mut c.f);
            let ls = dct_linesize;
            let off = dct_offset;
            put_dct(s, &mut block[0], 0, &mut p0[dest_y_off..], ls, qscale);
            put_dct(s, &mut block[1], 1, &mut p0[dest_y_off + block_size as usize..], ls, qscale);
            put_dct(s, &mut block[2], 2, &mut p0[dest_y_off + off as usize..], ls, qscale);
            put_dct(s, &mut block[3], 3, &mut p0[dest_y_off + off as usize + block_size as usize..], ls, qscale);
            if !gray {
                if chroma_y_shift != 0 {
                    put_dct(s, &mut block[4], 4, &mut p1[dest_cb_off..], uvlinesize, chroma_qscale);
                    put_dct(s, &mut block[5], 5, &mut p2[dest_cr_off..], uvlinesize, chroma_qscale);
                } else {
                    let off = dct_offset >> 1;
                    let ls = dct_linesize >> 1;
                    put_dct(s, &mut block[4], 4, &mut p1[dest_cb_off..], ls, chroma_qscale);
                    put_dct(s, &mut block[5], 5, &mut p2[dest_cr_off..], ls, chroma_qscale);
                    put_dct(s, &mut block[6], 6, &mut p1[dest_cb_off + off as usize..], ls, chroma_qscale);
                    put_dct(s, &mut block[7], 7, &mut p2[dest_cr_off + off as usize..], ls, chroma_qscale);
                }
            }
        } else {
            let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
            let mut c = cur.borrow_mut();
            let (p0, p1, p2) = frame_planes_mut(&mut c.f);
            let idct_put = s.idsp.idct_put;
            let ls = dct_linesize;
            let off = dct_offset;
            let mut b;
            b = block[0].clone(); idct_put(&mut p0[dest_y_off..], ls, &mut b);
            b = block[1].clone(); idct_put(&mut p0[dest_y_off + block_size as usize..], ls, &mut b);
            b = block[2].clone(); idct_put(&mut p0[dest_y_off + off as usize..], ls, &mut b);
            b = block[3].clone(); idct_put(&mut p0[dest_y_off + off as usize + block_size as usize..], ls, &mut b);
            if !gray {
                if chroma_y_shift != 0 {
                    b = block[4].clone(); idct_put(&mut p1[dest_cb_off..], uvlinesize, &mut b);
                    b = block[5].clone(); idct_put(&mut p2[dest_cr_off..], uvlinesize, &mut b);
                } else {
                    let ls = uvlinesize << interlaced_dct;
                    let off = if interlaced_dct != 0 { uvlinesize } else { uvlinesize * block_size };
                    b = block[4].clone(); idct_put(&mut p1[dest_cb_off..], ls, &mut b);
                    b = block[5].clone(); idct_put(&mut p2[dest_cr_off..], ls, &mut b);
                    b = block[6].clone(); idct_put(&mut p1[dest_cb_off + off as usize..], ls, &mut b);
                    b = block[7].clone(); idct_put(&mut p2[dest_cr_off + off as usize..], ls, &mut b);
                    if chroma_x_shift == 0 {
                        // Chroma444
                        b = block[8].clone(); idct_put(&mut p1[dest_cb_off + block_size as usize..], ls, &mut b);
                        b = block[9].clone(); idct_put(&mut p2[dest_cr_off + block_size as usize..], ls, &mut b);
                        b = block[10].clone(); idct_put(&mut p1[dest_cb_off + block_size as usize + off as usize..], ls, &mut b);
                        b = block[11].clone(); idct_put(&mut p2[dest_cr_off + block_size as usize + off as usize..], ls, &mut b);
                    }
                }
            } // gray
        }
    }
}

/// `ff_mpv_reconstruct_mb()` (`mpegvideo_dec.c`).
pub fn ff_mpv_reconstruct_mb(s: &mut MpegEncContext, block: &mut [[i16; 64]; 12]) {
    let mb_xy = (s.mb_y * s.mb_stride + s.mb_x) as usize;

    // s->cur_pic.qscale_table[mb_xy] = s->qscale;
    {
        let pic = s.cur_pic.ptr.as_ref().expect("cur_pic");
        let mut p = pic.borrow_mut();
        let idx = p.qscale_table + mb_xy;
        if idx < p.qscale_table_base.len() {
            p.qscale_table_base[idx] = s.qscale as i8;
        }
    }

    let mbskip = {
        let idx = mb_xy;
        if idx < s.mbskip_table.len() {
            Some(idx)
        } else {
            None
        }
    };

    /* avoid copy if macroblock skipped in last frame too */
    if s.mb_skipped != 0 {
        s.mb_skipped = 0;
        debug_assert!(s.pict_type != AV_PICTURE_TYPE_I);
        if let Some(i) = mbskip {
            s.mbskip_table[i] = 1;
        }
    } else if s.cur_pic.reference == 0 {
        if let Some(i) = mbskip {
            s.mbskip_table[i] = 1;
        }
    } else if let Some(i) = mbskip {
        s.mbskip_table[i] = 0; /* not skipped */
    }

    if s.debug() & FF_DEBUG_DCT_COEFF != 0 {
        debug_dct_coeffs(s, block);
    }

    debug_assert!(
        (s.out_format <= FMT_H261)
            == (s.out_format == FMT_H261 || s.out_format == FMT_MPEG1)
    );
    if s.lowres() == 0 {
        if !CONFIG_SMALL {
            if s.out_format <= FMT_H261 {
                mpv_reconstruct_mb_internal(s, block, 0, DEFINITELY_MPEG12_H261);
            } else {
                mpv_reconstruct_mb_internal(s, block, 0, NOT_MPEG12_H261);
            }
        } else {
            mpv_reconstruct_mb_internal(s, block, 0, MAY_BE_MPEG12_H261);
        }
    } else {
        mpv_reconstruct_mb_internal(s, block, 1, MAY_BE_MPEG12_H261);
    }
}

// ============================================================================
// mpegvideo_motion.c — non-lowres motion compensation (full chain)
//
// The op_pix tables are always full `[[OpPixelsFunc; 4]; 4]` (put / avg are
// full tables; put_no_rnd is materialised into one — only width rows 0/1 are
// ever indexed, exactly as in C where put_no_rnd_pixels_tab is [3][4]).
// ============================================================================

/// Materialise `put_no_rnd_pixels_tab` (3x4, optional) into a full 4x4 table.
/// Unused width rows fall back to the 16-wide put (never indexed).
fn no_rnd_table(hdsp: &HpelDSPContext) -> [[OpPixelsFunc; 4]; 4] {
    let mut t: [[OpPixelsFunc; 4]; 4] =
        [[rustmpeg_codec_core::hpeldsp::put_pixels16_8_c; 4]; 4];
    for (w, row) in hdsp.put_no_rnd_pixels_tab.iter().enumerate() {
        for (d, f) in row.iter().enumerate() {
            if let Some(f) = f {
                t[w][d] = *f;
            }
        }
    }
    t
}

/// `hpel_motion()` (`mpegvideo_motion.c`, static inline).
#[allow(clippy::too_many_arguments)]
fn hpel_motion(
    s: &mut MpegEncContext,
    dest: &mut [u8],
    dest_off: usize,
    refp: &[u8],
    src_x: i32,
    src_y: i32,
    pix_op: &[OpPixelsFunc; 4],
    motion_x: i32,
    motion_y: i32,
) -> i32 {
    let mut dxy = 0usize;
    let mut emu: i32 = 0;
    let linesize = s.linesize;
    let width = s.width;
    let height = s.height;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let emu_fn = s.vdsp.emulated_edge_mc;

    let mut src_x = src_x;
    let mut src_y = src_y;
    src_x += motion_x >> 1;
    src_y += motion_y >> 1;

    /* WARNING: do no forget half pels */
    src_x = rustmpeg_util::av_clip(src_x, -16, width);
    if src_x != width {
        dxy |= (motion_x & 1) as usize;
    }
    src_y = rustmpeg_util::av_clip(src_y, -16, height);
    if src_y != height {
        dxy |= ((motion_y & 1) << 1) as usize;
    }

    let h_edge = ffmax(h_edge_pos - (motion_x & 1) - 7, 0);
    let v_edge = ffmax(v_edge_pos - (motion_y & 1) - 7, 0);
    let out = (src_x as u32) >= h_edge as u32 || (src_y as u32) >= v_edge as u32;

    let mut src_off: isize = src_y as isize * linesize + src_x as isize;
    if out {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (9 * linesize + 9 + 64).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(edge, refp, linesize, linesize, 9, 9, src_x, src_y, h_edge_pos, v_edge_pos);
        src_off = 0;
        emu = 1;
    }
    let op = pix_op[dxy];
    let d = if dest_off <= dest.len() {
        &mut dest[dest_off..]
    } else {
        &mut []
    };
    if emu != 0 {
        let edge = &s.sc.edge_emu_buffer;
        op(d, &edge[src_off.max(0) as usize..], linesize, 8);
    } else {
        op(d, slice_at(refp, src_off), linesize, 8);
    }
    emu
}

/// `mpeg_motion_internal()` (`mpegvideo_motion.c`, static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn mpeg_motion_internal(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    field_based: i32,
    bottom_field: i32,
    field_select: i32,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    h: i32,
    is_mpeg12: i32,
    is_16x8: i32,
    mb_y: i32,
) {
    let v_edge_pos = s.v_edge_pos >> field_based;
    let linesize = s.cur_pic.linesize[0] << field_based;
    let uvlinesize = s.cur_pic.linesize[1] << field_based;
    let block_y_half = field_based | is_16x8;
    let slinesize = s.linesize;
    let suvlinesize = s.uvlinesize;
    let mb_x = s.mb_x;
    let out_format = s.out_format;
    let workaround_bugs = s.workaround_bugs;
    let chroma_x_shift = s.chroma_x_shift;
    let chroma_y_shift = s.chroma_y_shift;
    let gray = s.gray();
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos_full = s.v_edge_pos;
    let codec_id = s.codec_id;
    let emu_fn = s.vdsp.emulated_edge_mc;
    let config_small = CONFIG_SMALL;

    let mut dxy = ((motion_y & 1) << 1) | (motion_x & 1);
    let mut src_x = mb_x * 16 + (motion_x >> 1);
    let mut src_y = (mb_y << (4 - block_y_half)) + (motion_y >> 1);

    let (uvdxy, uvsrc_x, uvsrc_y);
    if is_mpeg12 == 0 && out_format == FMT_H263 {
        if workaround_bugs & FF_BUG_HPEL_CHROMA != 0 && field_based != 0 {
            let mx = (motion_x >> 1) | (motion_x & 1);
            let my = motion_y >> 1;
            uvdxy = ((my & 1) << 1) | (mx & 1);
            uvsrc_x = mb_x * 8 + (mx >> 1);
            uvsrc_y = (mb_y << (3 - block_y_half)) + (my >> 1);
        } else {
            uvdxy = dxy | (motion_y & 2) | ((motion_x & 2) >> 1);
            uvsrc_x = src_x >> 1;
            uvsrc_y = src_y >> 1;
        }
        // Even chroma mv's are full pel in H261
    } else if (!config_small && is_mpeg12 == 0) || (config_small && out_format == FMT_H261) {
        debug_assert!(out_format == FMT_H261);
        let mx = motion_x / 4;
        let my = motion_y / 4;
        uvdxy = 0;
        uvsrc_x = mb_x * 8 + mx;
        uvsrc_y = mb_y * 8 + my;
    } else {
        debug_assert!(out_format == FMT_MPEG1);
        if chroma_y_shift != 0 {
            let mx = motion_x / 2;
            let my = motion_y / 2;
            uvdxy = ((my & 1) << 1) | (mx & 1);
            uvsrc_x = mb_x * 8 + (mx >> 1);
            uvsrc_y = (mb_y << (3 - block_y_half)) + (my >> 1);
        } else if chroma_x_shift != 0 {
            // Chroma422
            let mx = motion_x / 2;
            uvdxy = ((motion_y & 1) << 1) | (mx & 1);
            uvsrc_x = mb_x * 8 + (mx >> 1);
            uvsrc_y = src_y;
        } else {
            // Chroma444
            uvdxy = dxy;
            uvsrc_x = src_x;
            uvsrc_y = src_y;
        }
    }

    let mut py_off: isize = src_y as isize * linesize + src_x as isize;
    let mut pcb_off: isize = uvsrc_y as isize * uvlinesize + uvsrc_x as isize;
    let mut pcr_off: isize = pcb_off;

    let h_edge = ffmax(h_edge_pos - (motion_x & 1) - 15, 0);
    let v_edge = ffmax(v_edge_pos - (motion_y & 1) - h + 1, 0);
    let out = (src_x as u32) >= h_edge as u32 || (src_y as u32) >= v_edge as u32;
    let mut emu = false;
    if out {
        if is_mpeg12 != 0
            || (config_small
                && (codec_id == AV_CODEC_ID_MPEG2VIDEO || codec_id == AV_CODEC_ID_MPEG1VIDEO))
        {
            let avctx = s.avctx.borrow();
            av_log(
                Some(&avctx.opts),
                AV_LOG_DEBUG,
                &format!("MPEG motion vector out of boundary ({src_x} {src_y})\n"),
            );
            return;
        }
        emu = true;
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (18 * slinesize + 19 * suvlinesize).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        let sy_emu = (src_y as u32).wrapping_shl(field_based as u32) as i32;
        emu_fn(
            edge,
            refp[0],
            slinesize,
            slinesize,
            17,
            17 + field_based,
            src_x,
            sy_emu,
            h_edge_pos,
            v_edge_pos_full,
        );
        let ubuf_off = 18 * slinesize;
        let mut vbuf_off = ubuf_off + 10 * suvlinesize;
        if workaround_bugs & FF_BUG_IEDGE != 0 {
            vbuf_off -= suvlinesize;
        }
        if !gray {
            let uvsy_emu = (uvsrc_y as u32).wrapping_shl(field_based as u32) as i32;
            emu_fn(
                &mut edge[ubuf_off.max(0) as usize..],
                refp[1],
                suvlinesize,
                suvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsy_emu,
                h_edge_pos >> 1,
                v_edge_pos_full >> 1,
            );
            emu_fn(
                &mut edge[vbuf_off.max(0) as usize..],
                refp[2],
                suvlinesize,
                suvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsy_emu,
                h_edge_pos >> 1,
                v_edge_pos_full >> 1,
            );
        }
        py_off = 0;
        pcb_off = ubuf_off;
        pcr_off = vbuf_off;
    }

    let mut dy = dest_y_off;
    let mut dcb = dest_cb_off;
    let mut dcr = dest_cr_off;
    if bottom_field != 0 {
        dy = (dy as isize + slinesize) as usize;
        dcb = (dcb as isize + suvlinesize) as usize;
        dcr = (dcr as isize + suvlinesize) as usize;
    }
    if field_select != 0 {
        py_off += slinesize;
        pcb_off += suvlinesize;
        pcr_off += suvlinesize;
    }

    {
        let d = if dy <= dest_y.len() { &mut dest_y[dy..] } else { &mut [] };
        let op = pix_op[0][dxy as usize];
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            op(d, &edge[py_off.max(0) as usize..], linesize, h);
        } else {
            op(d, slice_at(refp[0], py_off), linesize, h);
        }
    }
    if !gray {
        let op = pix_op[chroma_x_shift as usize][uvdxy as usize];
        let dcb_s = if dcb <= dest_cb.len() { &mut dest_cb[dcb..] } else { &mut [] };
        let dcr_s = if dcr <= dest_cr.len() { &mut dest_cr[dcr..] } else { &mut [] };
        let ch = h >> chroma_y_shift;
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            op(dcb_s, &edge[pcb_off.max(0) as usize..], uvlinesize, ch);
            op(dcr_s, &edge[pcr_off.max(0) as usize..], uvlinesize, ch);
        } else {
            op(dcb_s, slice_at(refp[1], pcb_off), uvlinesize, ch);
            op(dcr_s, slice_at(refp[2], pcr_off), uvlinesize, ch);
        }
    }
    if is_mpeg12 == 0
        && (CONFIG_H261_DECODER || CONFIG_H261_DECODER)
        && out_format == FMT_H261
    {
        ff_h261_loop_filter(s);
    }
}

/// `mpeg_motion()` (`mpegvideo_motion.c`, static).
#[allow(clippy::too_many_arguments)]
fn mpeg_motion(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    field_select: i32,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    h: i32,
    is_16x8: i32,
    mb_y: i32,
) {
    let is_mpeg12 = if !CONFIG_SMALL && s.out_format == FMT_MPEG1 { 1 } else { 0 };
    mpeg_motion_internal(
        s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
        0, 0, field_select, refp, pix_op, motion_x, motion_y, h, is_mpeg12, is_16x8, mb_y,
    );
}

/// `mpeg_motion_field()` (`mpegvideo_motion.c`, static).
#[allow(clippy::too_many_arguments)]
fn mpeg_motion_field(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    bottom_field: i32,
    field_select: i32,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    mb_y: i32,
) {
    let is_mpeg12 = if !CONFIG_SMALL && s.out_format == FMT_MPEG1 { 1 } else { 0 };
    mpeg_motion_internal(
        s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
        1, bottom_field, field_select, refp, pix_op, motion_x, motion_y, 8, is_mpeg12, 0, mb_y,
    );
}

/// `put_obmc()` (`mpegvideo_motion.c`, static inline).
fn put_obmc(dst: &mut [u8], src: [&[u8]; 5], stride: isize) {
    let top = src[1];
    let left = src[2];
    let mid = src[0];
    let right = src[3];
    let bottom = src[4];

    macro_rules! obmc_filter {
        ($x:expr, $t:expr, $l:expr, $m:expr, $r:expr, $b:expr) => {{
            let x = $x;
            let v = ($t * i32::from(top[x])
                + $l * i32::from(left[x])
                + $m * i32::from(mid[x])
                + $r * i32::from(right[x])
                + $b * i32::from(bottom[x])
                + 4)
                >> 3;
            dst[x] = v as u8;
        }};
    }
    macro_rules! obmc_filter4 {
        ($x:expr, $t:expr, $l:expr, $m:expr, $r:expr, $b:expr) => {{
            let x = $x;
            obmc_filter!(x, $t, $l, $m, $r, $b);
            obmc_filter!(x + 1, $t, $l, $m, $r, $b);
            obmc_filter!(x + stride as usize, $t, $l, $m, $r, $b);
            obmc_filter!(x + 1 + stride as usize, $t, $l, $m, $r, $b);
        }};
    }

    let s0 = 0usize;
    let s1 = stride as usize;
    let s2 = 2 * s1;
    let s3 = 3 * s1;
    let s4 = 4 * s1;
    let s5 = 5 * s1;
    let s6 = 6 * s1;
    let s7 = 7 * s1;
    obmc_filter!(s0, 2, 2, 4, 0, 0);
    obmc_filter!(s0 + 1, 2, 1, 5, 0, 0);
    obmc_filter4!(s0 + 2, 2, 1, 5, 0, 0);
    obmc_filter4!(s0 + 4, 2, 0, 5, 1, 0);
    obmc_filter!(s0 + 6, 2, 0, 5, 1, 0);
    obmc_filter!(s0 + 7, 2, 0, 4, 2, 0);
    obmc_filter!(s1, 1, 2, 5, 0, 0);
    obmc_filter!(s1 + 1, 1, 2, 5, 0, 0);
    obmc_filter!(s1 + 6, 1, 0, 5, 2, 0);
    obmc_filter!(s1 + 7, 1, 0, 5, 2, 0);
    obmc_filter4!(s2, 1, 2, 5, 0, 0);
    obmc_filter4!(s2 + 2, 1, 1, 6, 0, 0);
    obmc_filter4!(s2 + 4, 1, 0, 6, 1, 0);
    obmc_filter4!(s2 + 6, 1, 0, 5, 2, 0);
    obmc_filter4!(s3, 0, 2, 5, 0, 1);
    obmc_filter4!(s3 + 2, 0, 1, 6, 0, 1);
    obmc_filter4!(s3 + 4, 0, 0, 6, 1, 1);
    obmc_filter4!(s3 + 6, 0, 0, 5, 2, 1);
    obmc_filter!(s4, 0, 2, 5, 0, 1);
    obmc_filter!(s4 + 1, 0, 2, 5, 0, 1);
    obmc_filter4!(s4 + 2, 0, 1, 5, 0, 2);
    obmc_filter4!(s4 + 4, 0, 0, 5, 1, 2);
    obmc_filter!(s4 + 6, 0, 0, 5, 2, 1);
    obmc_filter!(s4 + 7, 0, 0, 5, 2, 1);
    obmc_filter!(s5, 0, 2, 4, 0, 2);
    obmc_filter!(s5 + 1, 0, 1, 5, 0, 2);
    obmc_filter!(s5 + 6, 0, 0, 5, 1, 2);
    obmc_filter!(s5 + 7, 0, 0, 4, 2, 2);
}

/// `obmc_motion()` (`mpegvideo_motion.c`, static inline).
#[allow(clippy::too_many_arguments)]
fn obmc_motion(
    s: &mut MpegEncContext,
    dest: &mut [u8],
    dest_off: usize,
    refp: &[u8],
    src_x: i32,
    src_y: i32,
    pix_op: &[OpPixelsFunc; 4],
    mv: [[i16; 2]; 5],
) {
    const MID: usize = 0;
    let linesize = s.linesize;
    let obmc_off = s.sc.obmc_scratchpad;
    let scratch_len = s.sc.scratchpad_buf.len();
    let mut ptr: [Option<usize>; 5] = [None; 5];
    // ptr[i] = offset into scratchpad_buf (or None = reuse ptr[MID]).
    let mut mid_off: usize = 0;
    for i in 0..5 {
        if i != 0 && mv[i][0] == mv[MID][0] && mv[i][1] == mv[MID][1] {
            ptr[i] = ptr[MID];
        } else {
            let off = obmc_off + 8 * (i & 1) + linesize as usize * 8 * (i >> 1);
            ptr[i] = Some(off);
            if i == MID {
                mid_off = off;
            }
            let _ = scratch_len;
            // hpel_motion writes into scratchpad_buf[off..]; we need a
            // mutable view of the scratchpad.  Take it out, run, put back.
            let mut buf = std::mem::take(&mut s.sc.scratchpad_buf);
            let need = off + 8 * linesize.max(0) as usize + 64;
            if buf.len() < need {
                buf.resize(need, 0);
            }
            let d = &mut buf[off..];
            hpel_motion(s, d, 0, refp, src_x, src_y, pix_op, mv[i][0] as i32, mv[i][1] as i32);
            s.sc.scratchpad_buf = buf;
        }
    }
    // Gather the 5 source slices from the scratchpad.
    let mut srcs: [&[u8]; 5] = [&[], &[], &[], &[], &[]];
    {
        let buf = &s.sc.scratchpad_buf;
        for i in 0..5 {
            if let Some(off) = ptr[i] {
                srcs[i] = if off <= buf.len() { &buf[off..] } else { &[] };
            } else {
                srcs[i] = srcs[MID];
            }
        }
    }
    let d = if dest_off <= dest.len() { &mut dest[dest_off..] } else { &mut [] };
    put_obmc(d, srcs, linesize);
}

/// `qpel_motion()` (`mpegvideo_motion.c`, static inline).
#[allow(clippy::too_many_arguments)]
fn qpel_motion(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    field_based: i32,
    bottom_field: i32,
    field_select: i32,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    qpix_op: &[[QpelMcFunc; 16]; 2],
    motion_x: i32,
    motion_y: i32,
    h: i32,
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let slinesize = s.linesize;
    let suvlinesize = s.uvlinesize;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos_full = s.v_edge_pos;
    let workaround_bugs = s.workaround_bugs;
    let gray = s.gray();
    let emu_fn = s.vdsp.emulated_edge_mc;

    let dxy = (((motion_y & 3) << 2) | (motion_x & 3)) as usize;

    let mut src_x = mb_x * 16 + (motion_x >> 2);
    let mut src_y = mb_y * (16 >> field_based) + (motion_y >> 2);

    let v_edge_pos = v_edge_pos_full >> field_based;
    let linesize = slinesize << field_based;
    let uvlinesize = suvlinesize << field_based;

    let (mut mx, mut my);
    if field_based != 0 {
        mx = motion_x / 2;
        my = motion_y >> 1;
    } else if workaround_bugs & FF_BUG_QPEL_CHROMA2 != 0 {
        const RTAB: [i32; 8] = [0, 0, 1, 1, 0, 0, 0, 1];
        mx = (motion_x >> 1) + RTAB[(motion_x & 7) as usize];
        my = (motion_y >> 1) + RTAB[(motion_y & 7) as usize];
    } else if workaround_bugs & FF_BUG_QPEL_CHROMA != 0 {
        mx = (motion_x >> 1) | (motion_x & 1);
        my = (motion_y >> 1) | (motion_y & 1);
    } else {
        mx = motion_x / 2;
        my = motion_y / 2;
    }
    mx = (mx >> 1) | (mx & 1);
    my = (my >> 1) | (my & 1);

    let uvdxy = ((mx & 1) | ((my & 1) << 1)) as usize;
    mx >>= 1;
    my >>= 1;

    let uvsrc_x = mb_x * 8 + mx;
    let uvsrc_y = mb_y * (8 >> field_based) + my;

    let mut py_off: isize = src_y as isize * linesize + src_x as isize;
    let mut pcb_off: isize = uvsrc_y as isize * uvlinesize + uvsrc_x as isize;
    let mut pcr_off: isize = pcb_off;

    let h_edge = ffmax(h_edge_pos - (motion_x & 3) - 15, 0);
    let v_edge = ffmax(v_edge_pos - (motion_y & 3) - h + 1, 0);
    let out = (src_x as u32) >= h_edge as u32 || (src_y as u32) >= v_edge as u32;
    let mut emu = false;
    if out {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (18 * slinesize + 19 * suvlinesize).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(
            edge,
            refp[0],
            slinesize,
            slinesize,
            17,
            17 + field_based,
            src_x,
            src_y * (1 << field_based),
            h_edge_pos,
            v_edge_pos_full,
        );
        let ubuf_off = 18 * slinesize;
        let mut vbuf_off = ubuf_off + 10 * suvlinesize;
        if workaround_bugs & FF_BUG_IEDGE != 0 {
            vbuf_off -= suvlinesize;
        }
        if !gray {
            emu_fn(
                &mut edge[ubuf_off.max(0) as usize..],
                refp[1],
                suvlinesize,
                suvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y * (1 << field_based),
                h_edge_pos >> 1,
                v_edge_pos_full >> 1,
            );
            emu_fn(
                &mut edge[vbuf_off.max(0) as usize..],
                refp[2],
                suvlinesize,
                suvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y * (1 << field_based),
                h_edge_pos >> 1,
                v_edge_pos_full >> 1,
            );
        }
        py_off = 0;
        pcb_off = ubuf_off;
        pcr_off = vbuf_off;
        emu = true;
    }

    if field_based == 0 {
        let op = qpix_op[0][dxy];
        let d = if dest_y_off <= dest_y.len() { &mut dest_y[dest_y_off..] } else { &mut [] };
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            op(d, &edge[py_off.max(0) as usize..], linesize);
        } else {
            op(d, slice_at(refp[0], py_off), linesize);
        }
    } else {
        let mut dy = dest_y_off;
        let mut dcb = dest_cb_off;
        let mut dcr = dest_cr_off;
        if bottom_field != 0 {
            dy = (dy as isize + slinesize) as usize;
            dcb = (dcb as isize + suvlinesize) as usize;
            dcr = (dcr as isize + suvlinesize) as usize;
        }
        if field_select != 0 {
            py_off += slinesize;
            pcb_off += suvlinesize;
            pcr_off += suvlinesize;
        }
        // damn interlaced mode
        let op = qpix_op[1][dxy];
        // The two 8-wide writes are adjacent but the slices overlap
        // (dest_y[dy+8..] is a suffix of dest_y[dy..]), so call op twice with
        // separate reborrows instead of holding two &mut at once.
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            let p = &edge[py_off.max(0) as usize..];
            let p2 = &edge[(py_off + 8).max(0) as usize..];
            if dy <= dest_y.len() {
                op(&mut dest_y[dy..], p, linesize);
            }
            if dy + 8 <= dest_y.len() {
                op(&mut dest_y[dy + 8..], p2, linesize);
            }
        } else {
            if dy <= dest_y.len() {
                op(&mut dest_y[dy..], slice_at(refp[0], py_off), linesize);
            }
            if dy + 8 <= dest_y.len() {
                op(&mut dest_y[dy + 8..], slice_at(refp[0], py_off + 8), linesize);
            }
        }
        let _ = (dcb, dcr);
    }
    if !gray {
        let op = pix_op[1][uvdxy];
        let ch = h >> 1;
        let dcr_s = if dest_cr_off <= dest_cr.len() { &mut dest_cr[dest_cr_off..] } else { &mut [] };
        let dcb_s = if dest_cb_off <= dest_cb.len() { &mut dest_cb[dest_cb_off..] } else { &mut [] };
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            op(dcr_s, &edge[pcr_off.max(0) as usize..], uvlinesize, ch);
            op(dcb_s, &edge[pcb_off.max(0) as usize..], uvlinesize, ch);
        } else {
            op(dcr_s, slice_at(refp[2], pcr_off), uvlinesize, ch);
            op(dcb_s, slice_at(refp[1], pcb_off), uvlinesize, ch);
        }
    }
}

/// `chroma_4mv_motion()` (`mpegvideo_motion.c`, static).
#[allow(clippy::too_many_arguments)]
fn chroma_4mv_motion(
    s: &mut MpegEncContext,
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_cb_off: usize,
    dest_cr_off: usize,
    refp: [&[u8]; 3],
    pix_op: &[OpPixelsFunc; 4],
    mx: i32,
    my: i32,
) {
    let width = s.width;
    let height = s.height;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let uvlinesize = s.uvlinesize;
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let emu_fn = s.vdsp.emulated_edge_mc;

    /* In case of 8X8, we construct a single chroma motion vector
     * with a special rounding */
    let mut mx = ff_h263_round_chroma(mx);
    let mut my = ff_h263_round_chroma(my);

    let mut dxy = ((my & 1) << 1) | (mx & 1);
    mx >>= 1;
    my >>= 1;

    let mut src_x = mb_x * 8 + mx;
    let mut src_y = mb_y * 8 + my;
    src_x = rustmpeg_util::av_clip(src_x, -8, width >> 1);
    if src_x == (width >> 1) {
        dxy &= !1;
    }
    src_y = rustmpeg_util::av_clip(src_y, -8, height >> 1);
    if src_y == (height >> 1) {
        dxy &= !2;
    }

    let offset: isize = src_y as isize * uvlinesize + src_x as isize;
    let h_edge = ffmax((h_edge_pos >> 1) - (dxy & 1) - 7, 0);
    let v_edge = ffmax((v_edge_pos >> 1) - (dxy >> 1) - 7, 0);
    let out = (src_x as u32) >= h_edge as u32 || (src_y as u32) >= v_edge as u32;
    let mut emu = false;
    let mut off = offset;
    if out {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (9 * uvlinesize + 9 + 64).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(edge, refp[1], uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos >> 1, v_edge_pos >> 1);
        off = 0;
        emu = true;
    }
    let op = pix_op[dxy as usize];
    let dcb = if dest_cb_off <= dest_cb.len() { &mut dest_cb[dest_cb_off..] } else { &mut [] };
    if emu {
        let edge = &s.sc.edge_emu_buffer;
        op(dcb, &edge[off.max(0) as usize..], uvlinesize, 8);
    } else {
        op(dcb, slice_at(refp[1], off), uvlinesize, 8);
    }

    let mut off2 = offset;
    let mut emu2 = false;
    if out {
        let edge = &mut s.sc.edge_emu_buffer;
        emu_fn(edge, refp[2], uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos >> 1, v_edge_pos >> 1);
        off2 = 0;
        emu2 = true;
    }
    let dcr = if dest_cr_off <= dest_cr.len() { &mut dest_cr[dest_cr_off..] } else { &mut [] };
    if emu2 {
        let edge = &s.sc.edge_emu_buffer;
        op(dcr, &edge[off2.max(0) as usize..], uvlinesize, 8);
    } else {
        op(dcr, slice_at(refp[2], off2), uvlinesize, 8);
    }
}

/// `prefetch_motion()` (`mpegvideo_motion.c`, static inline).  The local
/// `vdsp.prefetch` is `just_return`, so this is a no-op kept for fidelity.
fn prefetch_motion(s: &mut MpegEncContext, pix: [&[u8]; 3], dir: i32) {
    let shift = if s.quarter_sample != 0 { 2 } else { 1 };
    let mx = (s.mv[dir as usize][0][0] >> shift) + 16 * s.mb_x + 8;
    let my = (s.mv[dir as usize][0][1] >> shift) + 16 * s.mb_y;
    let linesize = s.linesize;
    let uvlinesize = s.uvlinesize;
    let off = mx as isize + (my + (s.mb_x & 3) * 4) as isize * linesize + 64;
    let prefetch = s.vdsp.prefetch;
    let p0 = if (off as usize) <= pix[0].len() { &pix[0][off.max(0) as usize..] } else { &[] };
    prefetch(p0, linesize, 4);
    let off = (mx >> 1) as isize + ((my >> 1) + (s.mb_x & 7)) as isize * uvlinesize + 64;
    let p1 = if (off as usize) <= pix[1].len() { &pix[1][off.max(0) as usize..] } else { &[] };
    let _ = (p1, pix[2], uvlinesize);
}

/// `apply_obmc()` (`mpegvideo_motion.c`, static inline).
fn apply_obmc(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let mb_stride = s.mb_stride;
    let b8_stride = s.b8_stride;
    let linesize = s.linesize;
    let gray = s.gray();
    let xy = mb_x + mb_y * mb_stride;
    let mot_stride = b8_stride;
    let mot_xy = mb_x * 2 + mb_y * 2 * mot_stride;

    debug_assert!(s.mb_skipped == 0);

    // mv_cache[4][4][2]
    let mut mv_cache = [[[0i16; 2]; 4]; 4];
    {
        let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
        let c = cur.borrow();
        let mv0 = &c.motion_val_base[0][c.motion_val[0]..];
        let mb_type = &c.mb_type_base[c.mb_type..];
        let get = |idx: i32| -> [i16; 2] {
            let i = idx as usize;
            [mv0[2 * i], mv0[2 * i + 1]]
        };
        mv_cache[1][1] = get(mot_xy);
        mv_cache[1][2] = get(mot_xy + 1);
        mv_cache[2][1] = get(mot_xy + mot_stride);
        mv_cache[2][2] = get(mot_xy + mot_stride + 1);
        mv_cache[3][1] = get(mot_xy + mot_stride);
        mv_cache[3][2] = get(mot_xy + mot_stride + 1);
        if mb_y == 0 || (mb_type[(xy - mb_stride) as usize] & 7) != 0 {
            mv_cache[0][1] = mv_cache[1][1];
            mv_cache[0][2] = mv_cache[1][2];
        } else {
            mv_cache[0][1] = get(mot_xy - mot_stride);
            mv_cache[0][2] = get(mot_xy - mot_stride + 1);
        }
        if mb_x == 0 || (mb_type[(xy - 1) as usize] & 7) != 0 {
            mv_cache[1][0] = mv_cache[1][1];
            mv_cache[2][0] = mv_cache[2][1];
        } else {
            mv_cache[1][0] = get(mot_xy - 1);
            mv_cache[2][0] = get(mot_xy - 1 + mot_stride);
        }
        if mb_x + 1 >= s.mb_width || (mb_type[(xy + 1) as usize] & 7) != 0 {
            mv_cache[1][3] = mv_cache[1][2];
            mv_cache[2][3] = mv_cache[2][2];
        } else {
            mv_cache[1][3] = get(mot_xy + 2);
            mv_cache[2][3] = get(mot_xy + 2 + mot_stride);
        }
    }

    let mut mx = 0i32;
    let mut my = 0i32;
    for i in 0..4 {
        let x = (i & 1) + 1;
        let y = (i >> 1) + 1;
        let mv = [
            mv_cache[y][x],
            mv_cache[y - 1][x],
            mv_cache[y][x - 1],
            mv_cache[y][x + 1],
            mv_cache[y + 1][x],
        ];
        let doff = dest_y_off + (i & 1) * 8 + (i >> 1) * 8 * linesize as usize;
        obmc_motion(
            s, dest_y, doff, refp[0],
            mb_x * 16 + (i as i32 & 1) * 8, mb_y * 16 + (i as i32 >> 1) * 8,
            &pix_op[1], mv,
        );
        mx += mv[0][0] as i32;
        my += mv[0][1] as i32;
    }
    if !gray {
        chroma_4mv_motion(
            s, dest_cb, dest_cr, dest_cb_off, dest_cr_off,
            refp, &pix_op[1], mx, my,
        );
    }
}

/// `apply_8x8()` (`mpegvideo_motion.c`, static inline).
#[allow(clippy::too_many_arguments)]
fn apply_8x8(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    dir: i32,
    refp: [&[u8]; 3],
    qpix_op: &[[QpelMcFunc; 16]; 2],
    pix_op: &[[OpPixelsFunc; 4]; 4],
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let linesize = s.linesize;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let width = s.width;
    let height = s.height;
    let gray = s.gray();
    let emu_fn = s.vdsp.emulated_edge_mc;

    let mut mx = 0i32;
    let mut my = 0i32;
    if s.quarter_sample != 0 {
        for i in 0..4 {
            let motion_x = s.mv[dir as usize][i][0];
            let motion_y = s.mv[dir as usize][i][1];
            let mut dxy = (((motion_y & 3) << 2) | (motion_x & 3)) as usize;
            let mut src_x = mb_x * 16 + (motion_x >> 2) + (i as i32 & 1) * 8;
            let mut src_y = mb_y * 16 + (motion_y >> 2) + (i as i32 >> 1) * 8;

            /* WARNING: do no forget half pels */
            src_x = rustmpeg_util::av_clip(src_x, -16, width);
            if src_x == width {
                dxy &= !3;
            }
            src_y = rustmpeg_util::av_clip(src_y, -16, height);
            if src_y == height {
                dxy &= !12;
            }

            let mut off: isize = src_y as isize * linesize + src_x as isize;
            let h_edge = ffmax(h_edge_pos - (motion_x & 3) - 7, 0);
            let v_edge = ffmax(v_edge_pos - (motion_y & 3) - 7, 0);
            let out = (src_x as u32) >= h_edge as u32 || (src_y as u32) >= v_edge as u32;
            let mut emu = false;
            if out {
                let edge = &mut s.sc.edge_emu_buffer;
                let need = (9 * linesize + 9 + 64).max(0) as usize;
                if edge.len() < need {
                    edge.resize(need, 0);
                }
                emu_fn(edge, refp[0], linesize, linesize, 9, 9, src_x, src_y, h_edge_pos, v_edge_pos);
                off = 0;
                emu = true;
            }
            let doff = dest_y_off + (i & 1) * 8 + (i >> 1) * 8 * linesize as usize;
            let op = qpix_op[1][dxy];
            let d = if doff <= dest_y.len() { &mut dest_y[doff..] } else { &mut [] };
            if emu {
                let edge = &s.sc.edge_emu_buffer;
                op(d, &edge[off.max(0) as usize..], linesize);
            } else {
                op(d, slice_at(refp[0], off), linesize);
            }
            mx += s.mv[dir as usize][i][0] / 2;
            my += s.mv[dir as usize][i][1] / 2;
        }
    } else {
        for i in 0..4 {
            let doff = dest_y_off + (i & 1) * 8 + (i >> 1) * 8 * linesize as usize;
            hpel_motion(
                s, dest_y, doff, refp[0],
                mb_x * 16 + (i as i32 & 1) * 8, mb_y * 16 + (i as i32 >> 1) * 8,
                &pix_op[1],
                s.mv[dir as usize][i][0], s.mv[dir as usize][i][1],
            );
            mx += s.mv[dir as usize][i][0];
            my += s.mv[dir as usize][i][1];
        }
    }
    if !gray {
        chroma_4mv_motion(
            s, dest_cb, dest_cr, dest_cb_off, dest_cr_off,
            refp, &pix_op[1], mx, my,
        );
    }
}

/// `mpv_motion_internal()` (`mpegvideo_motion.c`, static av_always_inline).
#[allow(clippy::too_many_arguments)]
fn mpv_motion_internal(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    mut dest_y_off: usize,
    mut dest_cb_off: usize,
    mut dest_cr_off: usize,
    dir: i32,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    qpix_op: &[[QpelMcFunc; 16]; 2],
    is_mpeg12: i32,
) {
    let mb_y = s.mb_y;
    let mv_type = s.mv_type;
    let obmc = s.obmc;
    let pict_type = s.pict_type;
    let picture_structure = s.picture_structure;
    let quarter_sample = s.quarter_sample;
    let chroma_y_shift = s.chroma_y_shift;
    let first_field = s.first_field;

    if is_mpeg12 == 0 && obmc != 0 && pict_type != AV_PICTURE_TYPE_B {
        apply_obmc(s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off, refp, pix_op);
        return;
    }

    match mv_type {
        MV_TYPE_16X16 => {
            if CONFIG_MPEG4_DECODER && is_mpeg12 == 0 && s.mcsel != 0 {
                ff_mpeg4_mcsel_motion(s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off, refp);
            } else if is_mpeg12 == 0 && quarter_sample != 0 {
                qpel_motion(
                    s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                    0, 0, 0, refp, pix_op, qpix_op,
                    s.mv[dir as usize][0][0], s.mv[dir as usize][0][1], 16,
                );
            } else if is_mpeg12 == 0 && s.mspel != 0 && s.codec_id == AV_CODEC_ID_WMV2 && CONFIG_WMV2_DECODER {
                ff_mspel_motion(
                    s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                    refp, pix_op, s.mv[dir as usize][0][0], s.mv[dir as usize][0][1], 16,
                );
            } else {
                mpeg_motion(
                    s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                    0, refp, pix_op, s.mv[dir as usize][0][0], s.mv[dir as usize][0][1], 16, 0, mb_y,
                );
            }
        }
        MV_TYPE_8X8 => {
            if is_mpeg12 == 0 {
                apply_8x8(
                    s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                    dir, refp, qpix_op, pix_op,
                );
            }
        }
        MV_TYPE_FIELD => {
            // Only MPEG-1/2 can have a picture_structure != PICT_FRAME here.
            if !CONFIG_SMALL {
                debug_assert!(is_mpeg12 != 0 || picture_structure == PICT_FRAME);
            }
            if (!CONFIG_SMALL && is_mpeg12 == 0) || picture_structure == PICT_FRAME {
                if is_mpeg12 == 0 && quarter_sample != 0 {
                    for i in 0..2usize {
                        qpel_motion(
                            s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                            1, i as i32, s.field_select[dir as usize][i], refp, pix_op, qpix_op,
                            s.mv[dir as usize][i][0], s.mv[dir as usize][i][1], 8,
                        );
                    }
                } else {
                    /* top field */
                    mpeg_motion_field(
                        s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                        0, s.field_select[dir as usize][0], refp, pix_op,
                        s.mv[dir as usize][0][0], s.mv[dir as usize][0][1], mb_y,
                    );
                    /* bottom field */
                    mpeg_motion_field(
                        s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                        1, s.field_select[dir as usize][1], refp, pix_op,
                        s.mv[dir as usize][1][0], s.mv[dir as usize][1][1], mb_y,
                    );
                }
            } else {
                debug_assert!(s.out_format == FMT_MPEG1);
                let mut r = refp;
                let mut snap = None;
                if picture_structure != s.field_select[dir as usize][0] + 1
                    && pict_type != AV_PICTURE_TYPE_B
                    && first_field == 0
                {
                    // Reference switches to the current picture (the other
                    // field, already decoded).  C reads and writes the same
                    // picture at disjoint field offsets; a snapshot is
                    // bit-exact and keeps the safe borrows disjoint.
                    snap = Some(dest_snapshot(dest_y, dest_cb, dest_cr));
                    let (sy, scb, scr) = snap.as_ref().unwrap();
                    r = [sy, scb, scr];
                }
                mpeg_motion(
                    s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                    s.field_select[dir as usize][0], r, pix_op,
                    s.mv[dir as usize][0][0], s.mv[dir as usize][0][1], 16, 0, mb_y >> 1,
                );
            }
        }
        MV_TYPE_16X8 => {
            if CONFIG_SMALL || is_mpeg12 != 0 {
                for i in 0..2usize {
                    let mut r2 = refp;
                    let mut snap = None;
                    if !(picture_structure == s.field_select[dir as usize][i] + 1
                        || pict_type == AV_PICTURE_TYPE_B
                        || first_field != 0)
                    {
                        snap = Some(dest_snapshot(dest_y, dest_cb, dest_cr));
                        let (sy, scb, scr) = snap.as_ref().unwrap();
                        r2 = [sy, scb, scr];
                    }
                    mpeg_motion(
                        s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                        s.field_select[dir as usize][i], r2, pix_op,
                        s.mv[dir as usize][i][0], s.mv[dir as usize][i][1], 8, 1,
                        (mb_y & !1) + i as i32,
                    );
                    dest_y_off += 16 * s.linesize as usize;
                    let dc = (16 >> chroma_y_shift) * s.uvlinesize as usize;
                    dest_cb_off += dc;
                    dest_cr_off += dc;
                }
            } else {
                // av_unreachable("MV_TYPE_16X8 is only used by MPEG-1/2")
                unreachable!("MV_TYPE_16X8 is only used by MPEG-1/2")
            }
        }
        MV_TYPE_DMV => {
            if CONFIG_SMALL || is_mpeg12 != 0 {
                if picture_structure == PICT_FRAME {
                    // Copy the op table (it is Copy) so reassigning from
                    // s.hdsp does not hold an immutable borrow of s across the
                    // &mut s motion calls.
                    let mut op = *pix_op;
                    for i in 0..2usize {
                        for j in 0..2usize {
                            mpeg_motion_field(
                                s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                                j as i32, (j ^ i) as i32, refp, &op,
                                s.mv[dir as usize][2 * i + j][0], s.mv[dir as usize][2 * i + j][1], mb_y,
                            );
                        }
                        op = s.hdsp.avg_pixels_tab;
                    }
                } else {
                    let mut op = *pix_op;
                    let mut r = refp;
                    let mut snap = None;
                    for i in 0..2usize {
                        mpeg_motion(
                            s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off,
                            (picture_structure != i as i32 + 1) as i32, r, &op,
                            s.mv[dir as usize][2 * i][0], s.mv[dir as usize][2 * i][1], 16, 0, mb_y >> 1,
                        );
                        // after put we make avg of the same block
                        op = s.hdsp.avg_pixels_tab;
                        // opposite parity is always in the same frame if this
                        // is the second field: snapshot the current picture
                        // (field 0 already written) for the i=1 iteration.
                        if first_field == 0 && i == 0 {
                            snap = Some(dest_snapshot(dest_y, dest_cb, dest_cr));
                            let (sy, scb, scr) = snap.as_ref().unwrap();
                            r = [sy, scb, scr];
                        }
                    }
                }
            } else {
                // av_unreachable("MV_TYPE_DMV is only used by MPEG-1/2")
                unreachable!("MV_TYPE_DMV is only used by MPEG-1/2")
            }
        }
        _ => {
            // av_unreachable("No other mpegvideo MV types exist")
            unreachable!("No other mpegvideo MV types exist")
        }
    }
}

/// Snapshot the current picture's planes.  The destination slices ARE the
/// current picture's planes from their origin, so copying them gives the
/// reference view used when C switches `ref_picture` to `cur_pic` (field
/// pictures).  C reads and writes the same picture at disjoint field offsets,
/// so the snapshot is bit-exact.
fn dest_snapshot(dest_y: &[u8], dest_cb: &[u8], dest_cr: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    (dest_y.to_vec(), dest_cb.to_vec(), dest_cr.to_vec())
}

/// `ff_mpv_motion()` (`mpegvideo_motion.c`).
#[allow(clippy::too_many_arguments)]
pub fn ff_mpv_motion(
    s: &mut MpegEncContext,
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    dir: i32,
    ref_which: RefPic,
    op_pix: [[OpPixelsFunc; 4]; 4],
    op_qpix: [[QpelMcFunc; 16]; 2],
) {
    debug_assert!(
        s.out_format == FMT_MPEG1 || s.out_format == FMT_H263 || s.out_format == FMT_H261
    );

    let cur_handle = s.cur_pic.ptr.clone().expect("cur_pic");
    let mut cur_b = cur_handle.borrow_mut();
    let (cur0, cur1, cur2) = frame_planes_mut(&mut cur_b.f);

    let ref_handle = s.ref_handle(ref_which).expect("ref_pic");
    let ref_b = ref_handle.borrow();
    let (r0, r1, r2) = frame_planes(&ref_b.f);

    prefetch_motion(s, [r0, r1, r2], dir);

    let is_mpeg12 = if !CONFIG_SMALL && s.out_format == FMT_MPEG1 { 1 } else { 0 };
    mpv_motion_internal(
        s, cur0, cur1, cur2, dest_y_off, dest_cb_off, dest_cr_off,
        dir, [r0, r1, r2], &op_pix, &op_qpix, is_mpeg12,
    );
}

// ============================================================================
// mpegutils.c — ff_draw_horiz_band / ff_print_debug_info2
// ============================================================================

/// `ff_draw_horiz_band()` (`libavcodec/mpegutils.c`).
#[allow(clippy::too_many_arguments)]
fn ff_draw_horiz_band(
    avctx: &AVCodecContext,
    cur: &AVFrame,
    last: Option<&AVFrame>,
    y: i32,
    h: i32,
    picture_structure: i32,
    first_field: i32,
    low_delay: i32,
    draw: DrawHorizBandFn,
) {
    let field_pic = picture_structure != PICT_FRAME;
    let mut h = h;
    let mut y = y;

    if field_pic {
        h <<= 1;
        y <<= 1;
    }
    h = ffmin(h, avctx.height() - y);

    if field_pic
        && first_field != 0
        && avctx.option_int("slice_flags") & SLICE_FLAG_ALLOW_FIELD as i64 == 0
    {
        return;
    }

    let src: &AVFrame = if cur.pict_type == AV_PICTURE_TYPE_B
        || low_delay != 0
        || avctx.option_int("slice_flags") & SLICE_FLAG_CODED_ORDER as i64 != 0
    {
        cur
    } else if let Some(l) = last {
        l
    } else {
        return;
    };

    let (_, v_shift) = av_pix_fmt_get_chroma_sub_sample(avctx.pix_fmt()).unwrap_or((1, 1));
    let mut offset = [0i32; AV_NUM_DATA_POINTERS];
    offset[0] = y * src.linesize[0];
    offset[1] = (y >> v_shift) * src.linesize[1];
    offset[2] = offset[1];
    emms_c();
    draw(avctx, src, &offset, y, picture_structure, h);
}

/// `AVMotionVector` (`libavutil/motion_vector.h`), written into the
/// `AV_FRAME_DATA_MOTION_VECTORS` side data as its native-endian C layout.
#[derive(Clone, Copy, Default)]
struct AVMotionVector {
    w: i16,
    h: i16,
    motion_x: i16,
    motion_y: i16,
    motion_scale: i16,
    dst_x: i16,
    dst_y: i16,
    src_x: i16,
    src_y: i16,
    source: i8,
    flags: u8,
}

impl AVMotionVector {
    fn to_ne_bytes(v: &AVMotionVector) -> [u8; 20] {
        let mut b = [0u8; 20];
        b[0..2].copy_from_slice(&v.w.to_ne_bytes());
        b[2..4].copy_from_slice(&v.h.to_ne_bytes());
        b[4..6].copy_from_slice(&v.motion_x.to_ne_bytes());
        b[6..8].copy_from_slice(&v.motion_y.to_ne_bytes());
        b[8..10].copy_from_slice(&v.motion_scale.to_ne_bytes());
        b[10..12].copy_from_slice(&v.dst_x.to_ne_bytes());
        b[12..14].copy_from_slice(&v.dst_y.to_ne_bytes());
        b[14..16].copy_from_slice(&v.src_x.to_ne_bytes());
        b[16..18].copy_from_slice(&v.src_y.to_ne_bytes());
        b[18] = v.source as u8;
        b[19] = v.flags;
        b
    }
}

/// `add_mb()` (`libavcodec/mpegutils.c`, static).
fn add_mb(
    mb: &mut AVMotionVector,
    mb_type: u32,
    dst_x: i32,
    dst_y: i32,
    motion_x: i32,
    motion_y: i32,
    motion_scale: i32,
    direction: i32,
) {
    use rustmpeg_codec_core::mpegutils::*;
    mb.w = if is_8x8(mb_type) || (mb_type & (1 << 5)) != 0 { 8 } else { 16 };
    mb.h = if is_8x8(mb_type) || is_16x8(mb_type) { 8 } else { 16 };
    mb.motion_x = motion_x as i16;
    mb.motion_y = motion_y as i16;
    mb.motion_scale = motion_scale as i16;
    mb.dst_x = dst_x as i16;
    mb.dst_y = dst_y as i16;
    mb.src_x = (dst_x + motion_x / motion_scale) as i16;
    mb.src_y = (dst_y + motion_y / motion_scale) as i16;
    mb.source = if direction != 0 { 1 } else { -1 };
    mb.flags = 0;
}

/// `HAS_MV_EXT(mb_type, flags, dir)` (`libavcodec/mpegutils.c`).
#[inline]
fn has_mv_ext(mb_type: u32, flags: [u32; 2], dir: usize) -> bool {
    mb_type & flags[dir] != 0
}

/// `get_type_mv_char()` (`libavcodec/mpegutils.c`, static).
fn get_type_mv_char(mb_type: u32, mb_type_mv_flags: [u32; 2]) -> char {
    use rustmpeg_codec_core::mpegutils::*;
    if is_pcm(mb_type) {
        'P'
    } else if is_acpred(mb_type) {
        'A'
    } else if is_intra4x4(mb_type) {
        'i'
    } else if is_intra16x16(mb_type) {
        'I'
    } else if is_direct(mb_type) && is_skip(mb_type) {
        'd'
    } else if is_direct(mb_type) {
        'D'
    } else if is_gmc(mb_type) && is_skip(mb_type) {
        'g'
    } else if is_gmc(mb_type) {
        'G'
    } else if is_skip(mb_type) {
        'S'
    } else if !has_mv_ext(mb_type, mb_type_mv_flags, 1) {
        '>'
    } else if !has_mv_ext(mb_type, mb_type_mv_flags, 0) {
        '<'
    } else {
        'X'
    }
}

/// `get_segmentation_char()` (`libavcodec/mpegutils.c`, static).
fn get_segmentation_char(mb_type: u32) -> char {
    use rustmpeg_codec_core::mpegutils::*;
    if is_8x8(mb_type) {
        '+'
    } else if is_16x8(mb_type) {
        '-'
    } else if (mb_type & (1 << 5)) != 0 {
        '|'
    } else if is_intra(mb_type) || is_16x16(mb_type) {
        ' '
    } else {
        '?'
    }
}

/// `get_interlacement_char()` (`libavcodec/mpegutils.c`, static).
fn get_interlacement_char(mb_type: u32) -> char {
    use rustmpeg_codec_core::mpegutils::*;
    if is_interlaced(mb_type) { '=' } else { ' ' }
}

/// `ff_print_debug_info2()` (`libavcodec/mpegutils.c`).
///
/// `motion_val0/1` are the flat `int16_t` motion-vector tables (C:
/// `int16_t (*motion_val[2])[2]`); pair element `2*xy`/`2*xy+1`.
#[allow(clippy::too_many_arguments)]
fn ff_print_debug_info2(
    avctx: &AVCodecContext,
    pict: &mut AVFrame,
    mbtype_table: &[u32],
    qscale_table: &[i8],
    motion_val0: &[i16],
    motion_val1: &[i16],
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    quarter_sample: i32,
) {
    use rustmpeg_codec_core::mpegutils::*;
    let is_h264 = avctx.codec_id == AV_CODEC_ID_H264;
    let mb_type_mv_flags: [u32; 2] = if is_h264 {
        [MB_TYPE_L0, MB_TYPE_L1]
    } else {
        [MB_TYPE_FORWARD_MV, MB_TYPE_BACKWARD_MV]
    };

    let motion: [&[i16]; 2] = [motion_val0, motion_val1];

    if avctx.option_int("export_side_data") & AV_CODEC_EXPORT_DATA_MVS as i64 != 0
        && !mbtype_table.is_empty()
        && !motion[0].is_empty()
    {
        let shift = 1 + quarter_sample;
        let scale = 1 << shift;
        let mv_sample_log2 = if is_h264 { 2 } else { 1 };
        let mv_stride = (mb_width << mv_sample_log2) + (!is_h264) as i32;
        let mut mvs: Vec<AVMotionVector> = Vec::new();

        for mb_y in 0..mb_height {
            for mb_x in 0..mb_width {
                let mb_type = mbtype_table[(mb_x + mb_y * mb_stride) as usize];
                for direction in 0..2 {
                    if !has_mv_ext(mb_type, mb_type_mv_flags, direction as usize) {
                        continue;
                    }
                    let mv = motion[direction as usize];
                    let get = |xy: i32| -> (i32, i32) {
                        let i = xy as usize;
                        (mv[2 * i] as i32, mv[2 * i + 1] as i32)
                    };
                    if is_8x8(mb_type) {
                        for i in 0..4 {
                            let sx = mb_x * 16 + 4 + 8 * (i & 1);
                            let sy = mb_y * 16 + 4 + 8 * (i >> 1);
                            let xy = (mb_x * 2 + (i & 1) + (mb_y * 2 + (i >> 1)) * mv_stride)
                                << (mv_sample_log2 - 1);
                            let (mx, my) = get(xy);
                            let mut v = AVMotionVector::default();
                            add_mb(&mut v, mb_type, sx, sy, mx, my, scale, direction);
                            mvs.push(v);
                        }
                    } else if is_16x8(mb_type) {
                        for i in 0..2 {
                            let sx = mb_x * 16 + 8;
                            let sy = mb_y * 16 + 4 + 8 * i;
                            let xy = (mb_x * 2 + (mb_y * 2 + i) * mv_stride) << (mv_sample_log2 - 1);
                            let (mut mx, mut my) = get(xy);
                            if is_interlaced(mb_type) {
                                my *= 2;
                            }
                            let mut v = AVMotionVector::default();
                            add_mb(&mut v, mb_type, sx, sy, mx, my, scale, direction);
                            mvs.push(v);
                        }
                    } else if (mb_type & (1 << 5)) != 0 {
                        // IS_8X16
                        for i in 0..2 {
                            let sx = mb_x * 16 + 4 + 8 * i;
                            let sy = mb_y * 16 + 8;
                            let xy = (mb_x * 2 + i + mb_y * 2 * mv_stride) << (mv_sample_log2 - 1);
                            let (mut mx, mut my) = get(xy);
                            if is_interlaced(mb_type) {
                                my *= 2;
                            }
                            let mut v = AVMotionVector::default();
                            add_mb(&mut v, mb_type, sx, sy, mx, my, scale, direction);
                            mvs.push(v);
                        }
                    } else {
                        let sx = mb_x * 16 + 8;
                        let sy = mb_y * 16 + 8;
                        let xy = (mb_x + mb_y * mv_stride) << mv_sample_log2;
                        let (mx, my) = get(xy);
                        let mut v = AVMotionVector::default();
                        add_mb(&mut v, mb_type, sx, sy, mx, my, scale, direction);
                        mvs.push(v);
                    }
                }
            }
        }

        if !mvs.is_empty() {
            let mut bytes = Vec::with_capacity(mvs.len() * 20);
            for v in &mvs {
                bytes.extend_from_slice(&AVMotionVector::to_ne_bytes(v));
            }
            if let Some(sd) = rustmpeg_util::av_frame_new_side_data(
                pict,
                rustmpeg_util::frame::frame_side_data::MOTION_VECTORS,
                bytes.len(),
            ) {
                sd.buf.make_mut().copy_from_slice(&bytes);
            }
        }
    }

    /* TODO: export all the following to make them accessible for users (and filters) */
    if !mbtype_table.is_empty() {
        let debug = avctx.option_int("debug");
        if debug & (FF_DEBUG_QP | FF_DEBUG_MB_TYPE) != 0 {
            let mut margin_left = 2;
            let mut n = mb_width << 4;
            while n / 10 != 0 {
                n /= 10;
                margin_left += 1;
            }
            let mut n = 0;
            if debug & FF_DEBUG_QP != 0 {
                n += 2;
            }
            if debug & FF_DEBUG_MB_TYPE != 0 {
                n += 3;
            }
            let x_step = if mb_width * 16 > 999 { 8 } else { 4 };
            av_log(
                Some(&avctx.opts),
                AV_LOG_DEBUG,
                &format!("New frame, type: {}\n", rustmpeg_util::av_get_picture_type_char(pict.pict_type)),
            );
            let mut line = " ".repeat(margin_left);
            let mut x = 0;
            while x < mb_width {
                line.push_str(&format!("{:<width$}", x << 4, width = (n * x_step) as usize));
                x += x_step;
            }
            av_log(Some(&avctx.opts), AV_LOG_DEBUG, &format!("{line}\n"));
            for y in 0..mb_height {
                let mut line = String::new();
                for x in 0..mb_width {
                    if x == 0 {
                        line.push_str(&format!("{:>width$} ", y << 4, width = (margin_left - 1) as usize));
                    }
                    if debug & FF_DEBUG_QP != 0 {
                        line.push_str(&format!("{:2}", qscale_table[(x + y * mb_stride) as usize]));
                    }
                    if debug & FF_DEBUG_MB_TYPE != 0 {
                        let mb_type = mbtype_table[(x + y * mb_stride) as usize];
                        line.push(get_type_mv_char(mb_type, mb_type_mv_flags));
                        line.push(get_segmentation_char(mb_type));
                        line.push(get_interlacement_char(mb_type));
                    }
                }
                av_log(Some(&avctx.opts), AV_LOG_DEBUG, &format!("{line}\n"));
            }
        }
    }
}

// ============================================================================
// h261.c — ff_h261_loop_filter
// ============================================================================

/// `h261_loop_filter()` (`h261.c`, static).
fn h261_loop_filter(src: &mut [u8], stride: isize) {
    let mut temp = [0i32; 64];
    for x in 0..8usize {
        temp[x] = 4 * rd_u8(src, x as isize);
        temp[x + 7 * 8] = 4 * rd_u8(src, x as isize + 7 * stride);
    }
    for y in 1..7usize {
        for x in 0..8usize {
            let xy = y as isize * stride + x as isize;
            let yz = y * 8 + x;
            temp[yz] = rd_u8(src, xy - stride) + 2 * rd_u8(src, xy) + rd_u8(src, xy + stride);
        }
    }
    for y in 0..8usize {
        let o = y as isize * stride;
        let v0 = (temp[y * 8] + 2) >> 2;
        let v7 = (temp[y * 8 + 7] + 2) >> 2;
        if let Some(b) = src.get_mut(o as usize) {
            *b = v0.clamp(0, 255) as u8;
        }
        if let Some(b) = src.get_mut((o + 7) as usize) {
            *b = v7.clamp(0, 255) as u8;
        }
        for x in 1..7usize {
            let xy = y as isize * stride + x as isize;
            let yz = y * 8 + x;
            let v = (temp[yz - 1] + 2 * temp[yz] + temp[yz + 1] + 8) >> 4;
            if let Some(b) = src.get_mut(xy as usize) {
                *b = v.clamp(0, 255) as u8;
            }
        }
    }
}

/// Bounds-checked mutable plane slice at byte offset `o`.
fn plane_slice_mut(p: &mut [u8], o: usize) -> &mut [u8] {
    if o <= p.len() {
        &mut p[o..]
    } else {
        &mut []
    }
}

/// `ff_h261_loop_filter()` (`h261.c`).
fn ff_h261_loop_filter(s: &mut MpegEncContext) {
    const IS_FIL: u32 = 1 << 0; // MB_TYPE_H261_FIL
    let linesize = s.linesize;
    let uvlinesize = s.uvlinesize;
    if s.mtype & IS_FIL as i32 == 0 {
        return;
    }
    let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
    let mut c = cur.borrow_mut();
    let (p0, p1, p2) = frame_planes_mut(&mut c.f);
    let d0 = s.dest[0];
    let d1 = s.dest[1];
    let d2 = s.dest[2];
    let ls = linesize;
    let uvs = uvlinesize;
    h261_loop_filter(plane_slice_mut(p0, d0), ls);
    h261_loop_filter(plane_slice_mut(p0, d0 + 8), ls);
    h261_loop_filter(plane_slice_mut(p0, (d0 as isize + 8 * ls) as usize), ls);
    h261_loop_filter(plane_slice_mut(p0, (d0 as isize + 8 * ls + 8) as usize), ls);
    h261_loop_filter(plane_slice_mut(p1, d1), uvs);
    h261_loop_filter(plane_slice_mut(p2, d2), uvs);
}

// ============================================================================
// wmv2dec.c — mspel motion + ff_wmv2_add_mb
// ============================================================================

/// `wmv2_mspel8_h_lowpass()` (`wmv2dec.c`, static).  Bounds-checked reads
/// against the full plane (the C reads src[-1] / src[9] inside the edge
/// border).
fn wmv2_mspel8_h_lowpass(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize, h: usize) {
    let at = |base: i64| -> i32 {
        if base >= 0 && (base as usize) < src.len() {
            src[base as usize] as i32
        } else {
            0
        }
    };
    for i in 0..h {
        let s = s_off as i64 + i as i64 * s_s as i64;
        let d = d_off + i * d_s;
        for x in 0..8i64 {
            let v = (9 * (at(s + x) + at(s + x + 1)) - (at(s + x - 1) + at(s + x + 2)) + 8) >> 4;
            let o = d + x as usize;
            if o < dst.len() {
                dst[o] = v.clamp(0, 255) as u8;
            }
        }
    }
}

/// `wmv2_mspel8_v_lowpass()` (`wmv2dec.c`, static).
fn wmv2_mspel8_v_lowpass(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize, w: usize) {
    let at = |base: i64| -> i32 {
        if base >= 0 && (base as usize) < src.len() {
            src[base as usize] as i32
        } else {
            0
        }
    };
    for i in 0..w {
        let s = s_off as i64 + i as i64;
        let ss = s_s as i64;
        let src_1 = at(s - ss);
        let src0 = at(s);
        let src1 = at(s + ss);
        let src2 = at(s + 2 * ss);
        let src3 = at(s + 3 * ss);
        let src4 = at(s + 4 * ss);
        let src5 = at(s + 5 * ss);
        let src6 = at(s + 6 * ss);
        let src7 = at(s + 7 * ss);
        let src8 = at(s + 8 * ss);
        let src9 = at(s + 9 * ss);
        let vals = [
            (9 * (src0 + src1) - (src_1 + src2) + 8) >> 4,
            (9 * (src1 + src2) - (src0 + src3) + 8) >> 4,
            (9 * (src2 + src3) - (src1 + src4) + 8) >> 4,
            (9 * (src3 + src4) - (src2 + src5) + 8) >> 4,
            (9 * (src4 + src5) - (src3 + src6) + 8) >> 4,
            (9 * (src5 + src6) - (src4 + src7) + 8) >> 4,
            (9 * (src6 + src7) - (src5 + src8) + 8) >> 4,
            (9 * (src7 + src8) - (src6 + src9) + 8) >> 4,
        ];
        for (r, v) in vals.iter().enumerate() {
            let o = d_off + i + r * d_s;
            if o < dst.len() {
                dst[o] = (*v).clamp(0, 255) as u8;
            }
        }
    }
}

/// `ff_put_pixels8_l2_8` wrapper (put, no avg) with the local i32 strides.
fn put_pixels8_l2(dst: &mut [u8], d_off: usize, d_s: usize, src1: &[u8], s1_off: usize, s1_s: usize, src2: &[u8], s2_off: usize, s2_s: usize, h: usize) {
    for y in 0..h {
        for x in 0..8 {
            let d = d_off + y * d_s + x;
            let a = {
                let o = s1_off + y * s1_s + x;
                if o < src1.len() { src1[o] } else { 0 }
            };
            let b = {
                let o = s2_off + y * s2_s + x;
                if o < src2.len() { src2[o] } else { 0 }
            };
            if d < dst.len() {
                dst[d] = ((u32::from(a) + u32::from(b) + 1) >> 1) as u8;
            }
        }
    }
}

// The 8 mspel kernels.  Signature: (dst, dst_off, dst_stride, src, src_off, src_stride).
type MspelKernel = fn(&mut [u8], usize, usize, &[u8], usize, usize);

fn put_mspel8_mc00_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    // ff_put_pixels8x8_c: 8 rows of 8 bytes at the given strides.
    for y in 0..8usize {
        for x in 0..8usize {
            let d = d_off + y * d_s + x;
            let s = s_off + y * s_s + x;
            if d < dst.len() && s < src.len() {
                dst[d] = src[s];
            }
        }
    }
}
fn put_mspel8_mc10_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    let mut half = [0u8; 64];
    wmv2_mspel8_h_lowpass(&mut half, 0, 8, src, s_off, s_s, 8);
    put_pixels8_l2(dst, d_off, d_s, src, s_off, s_s, &half, 0, 8, 8);
}
fn put_mspel8_mc20_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    wmv2_mspel8_h_lowpass(dst, d_off, d_s, src, s_off, s_s, 8);
}
fn put_mspel8_mc30_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    let mut half = [0u8; 64];
    wmv2_mspel8_h_lowpass(&mut half, 0, 8, src, s_off, s_s, 8);
    put_pixels8_l2(dst, d_off, d_s, src, s_off + 1, s_s, &half, 0, 8, 8);
}
fn put_mspel8_mc02_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    wmv2_mspel8_v_lowpass(dst, d_off, d_s, src, s_off, s_s, 8);
}
fn put_mspel8_mc12_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    let mut half_h = [0u8; 88];
    let mut half_v = [0u8; 64];
    let mut half_hv = [0u8; 64];
    let s_off_m = s_off.saturating_sub(s_s);
    wmv2_mspel8_h_lowpass(&mut half_h, 0, 8, src, s_off_m, s_s, 11);
    wmv2_mspel8_v_lowpass(&mut half_v, 0, 8, src, s_off, s_s, 8);
    wmv2_mspel8_v_lowpass(&mut half_hv, 0, 8, &half_h, 8, 8, 8);
    put_pixels8_l2(dst, d_off, d_s, &half_v, 0, 8, &half_hv, 0, 8, 8);
}
fn put_mspel8_mc22_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    let mut half_h = [0u8; 88];
    let s_off_m = s_off.saturating_sub(s_s);
    wmv2_mspel8_h_lowpass(&mut half_h, 0, 8, src, s_off_m, s_s, 11);
    wmv2_mspel8_v_lowpass(dst, d_off, d_s, &half_h, 8, 8, 8);
}
fn put_mspel8_mc32_c(dst: &mut [u8], d_off: usize, d_s: usize, src: &[u8], s_off: usize, s_s: usize) {
    let mut half_h = [0u8; 88];
    let mut half_v = [0u8; 64];
    let mut half_hv = [0u8; 64];
    let s_off_m = s_off.saturating_sub(s_s);
    wmv2_mspel8_h_lowpass(&mut half_h, 0, 8, src, s_off_m, s_s, 11);
    wmv2_mspel8_v_lowpass(&mut half_v, 0, 8, src, s_off + 1, s_s, 8);
    wmv2_mspel8_v_lowpass(&mut half_hv, 0, 8, &half_h, 8, 8, 8);
    put_pixels8_l2(dst, d_off, d_s, &half_v, 0, 8, &half_hv, 0, 8, 8);
}

/// `ff_mspel_motion()` (`wmv2dec.c`).
#[allow(clippy::too_many_arguments)]
fn ff_mspel_motion(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    refp: [&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    h: i32,
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let width = s.width;
    let height = s.height;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let slinesize = s.linesize;
    let suvlinesize = s.uvlinesize;
    let hshift = s.hshift;
    let gray = s.gray();
    let emu_fn = s.vdsp.emulated_edge_mc;
    let tab = s.put_mspel_pixels_tab;

    let mut dxy = ((motion_y & 1) << 1) | (motion_x & 1);
    dxy = 2 * dxy + hshift;
    let mut src_x = mb_x * 16 + (motion_x >> 1);
    let mut src_y = mb_y * 16 + (motion_y >> 1);

    /* WARNING: do no forget half pels */
    src_x = rustmpeg_util::av_clip(src_x, -16, width);
    src_y = rustmpeg_util::av_clip(src_y, -16, height);

    if src_x <= -16 || src_x >= width {
        dxy &= !3;
    }
    if src_y <= -16 || src_y >= height {
        dxy &= !4;
    }

    let linesize = slinesize;
    let uvlinesize = suvlinesize;
    let mut offset: isize = src_y as isize * linesize + src_x as isize;
    let mut emu = false;
    if src_x < 1 || src_y < 1 || src_x + 17 >= h_edge_pos || src_y + h + 1 >= v_edge_pos {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (19 * linesize + 19 + 64).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(edge, refp[0], linesize, linesize, 19, 19, src_x - 1, src_y - 1, h_edge_pos, v_edge_pos);
        offset = (1 + linesize) as isize;
        emu = true;
    }
    let kern = tab[dxy as usize];
    {
        let d = if dest_y_off <= dest_y.len() { &mut dest_y[dest_y_off..] } else { &mut [] };
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            kern(d, 0, linesize.max(0) as usize, edge, offset.max(0) as usize, linesize.max(0) as usize);
        } else {
            kern(d, 0, linesize.max(0) as usize, refp[0], offset.max(0) as usize, linesize.max(0) as usize);
        }
    }

    if gray {
        return;
    }

    let mut dxy = 0i32;
    if (motion_x & 3) != 0 {
        dxy |= 1;
    }
    if (motion_y & 3) != 0 {
        dxy |= 2;
    }
    let mx = motion_x >> 2;
    let my = motion_y >> 2;

    let mut src_x = mb_x * 8 + mx;
    let mut src_y = mb_y * 8 + my;
    src_x = rustmpeg_util::av_clip(src_x, -8, width >> 1);
    if src_x == (width >> 1) {
        dxy &= !1;
    }
    src_y = rustmpeg_util::av_clip(src_y, -8, height >> 1);
    if src_y == (height >> 1) {
        dxy &= !2;
    }
    let offset: isize = src_y as isize * uvlinesize + src_x as isize;
    let mut off = offset;
    if emu {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (9 * uvlinesize + 9 + 64).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(edge, refp[1], uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos >> 1, v_edge_pos >> 1);
        off = 0;
    }
    let op = pix_op[1][dxy as usize];
    let dcb = if dest_cb_off <= dest_cb.len() { &mut dest_cb[dest_cb_off..] } else { &mut [] };
    if emu {
        let edge = &s.sc.edge_emu_buffer;
        op(dcb, &edge[off.max(0) as usize..], uvlinesize, h >> 1);
    } else {
        op(dcb, slice_at(refp[1], off), uvlinesize, h >> 1);
    }

    let mut off2 = offset;
    if emu {
        let edge = &mut s.sc.edge_emu_buffer;
        emu_fn(edge, refp[2], uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos >> 1, v_edge_pos >> 1);
        off2 = 0;
    }
    let dcr = if dest_cr_off <= dest_cr.len() { &mut dest_cr[dest_cr_off..] } else { &mut [] };
    if emu {
        let edge = &s.sc.edge_emu_buffer;
        op(dcr, &edge[off2.max(0) as usize..], uvlinesize, h >> 1);
    } else {
        op(dcr, slice_at(refp[2], off2), uvlinesize, h >> 1);
    }
}

/// `wmv2_add_block()` (`wmv2dec.c`, static).
fn wmv2_add_block(s: &mut MpegEncContext, blocks1: &[[i16; 64]; 12], dst: &mut [u8], d_off: usize, stride: isize, n: usize) {
    if s.block_last_index[n] >= 0 {
        let block1 = blocks1[n];
        let mut block1 = block1;
        match s.abt_type_table[n] {
            0 => {
                let idct_add = s.idsp.idct_add;
                let d = if d_off <= dst.len() { &mut dst[d_off..] } else { &mut [] };
                idct_add(d, stride, &mut block1);
            }
            1 => {
                let d = if d_off <= dst.len() { &mut dst[d_off..] } else { &mut [] };
                rustmpeg_codec_core::simple_idct::ff_simple_idct84_add(d, stride, &mut block1);
                let d2 = if (d_off as isize + 4 * stride) as usize <= dst.len() {
                    let o = (d_off as isize + 4 * stride) as usize;
                    &mut dst[o..]
                } else {
                    &mut []
                };
                let mut b2 = s.abt_block2[n];
                rustmpeg_codec_core::simple_idct::ff_simple_idct84_add(d2, stride, &mut b2);
                s.abt_block2[n] = [0; 64];
            }
            2 => {
                let d = if d_off <= dst.len() { &mut dst[d_off..] } else { &mut [] };
                rustmpeg_codec_core::simple_idct::ff_simple_idct48_add(d, stride, &mut block1);
                let d2 = if d_off + 4 <= dst.len() { &mut dst[d_off + 4..] } else { &mut [] };
                let mut b2 = s.abt_block2[n];
                rustmpeg_codec_core::simple_idct::ff_simple_idct48_add(d2, stride, &mut b2);
                s.abt_block2[n] = [0; 64];
            }
            _ => {
                // av_unreachable("abt_type_table is read via decode012")
                unreachable!("abt_type_table is read via decode012")
            }
        }
    }
}

/// `ff_wmv2_add_mb()` (`wmv2dec.c`).
fn ff_wmv2_add_mb(s: &mut MpegEncContext, block1: &[[i16; 64]; 12], dest_y: &mut [u8], dest_cb: &mut [u8], dest_cr: &mut [u8]) {
    let linesize = s.linesize;
    let uvlinesize = s.uvlinesize;
    let d0 = s.dest[0];
    let d1 = s.dest[1];
    let d2 = s.dest[2];
    let ls = linesize as usize;
    let uvs = uvlinesize as usize;
    wmv2_add_block(s, block1, dest_y, d0, linesize, 0);
    wmv2_add_block(s, block1, dest_y, d0 + 8, linesize, 1);
    wmv2_add_block(s, block1, dest_y, d0 + 8 * ls, linesize, 2);
    wmv2_add_block(s, block1, dest_y, d0 + 8 * ls + 8, linesize, 3);
    if s.gray() {
        return;
    }
    wmv2_add_block(s, block1, dest_cb, d1, uvlinesize, 4);
    wmv2_add_block(s, block1, dest_cr, d2, uvlinesize, 5);
}

// ============================================================================
// mpeg4videodsp.c — gmc1_c / ff_gmc_c
// ============================================================================

/// `gmc1_c()` (`mpeg4videodsp.c`, static).
fn gmc1_c(dst: &mut [u8], src: &[u8], stride: isize, h: i32, x16: i32, y16: i32, rounder: i32) {
    let a = (16 - x16) * (16 - y16);
    let b = x16 * (16 - y16);
    let c = (16 - x16) * y16;
    let d = x16 * y16;
    let mut di: isize = 0;
    let mut si: isize = 0;
    for _ in 0..h {
        for n in 0..8usize {
            let v = a * rd_u8(src, si + n as isize)
                + b * rd_u8(src, si + n as isize + 1)
                + c * rd_u8(src, si + stride + n as isize)
                + d * rd_u8(src, si + stride + n as isize + 1)
                + rounder;
            let o = di + n as isize;
            if o >= 0 && (o as usize) < dst.len() {
                dst[o as usize] = (v >> 8).clamp(0, 255) as u8;
            }
        }
        di += stride;
        si += stride;
    }
}

/// `ff_gmc_c()` (`mpeg4videodsp.c`).
#[allow(clippy::too_many_arguments)]
fn ff_gmc_c(
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    h: i32,
    ox: i32,
    oy: i32,
    dxx: i32,
    dxy: i32,
    dyx: i32,
    dyy: i32,
    shift: i32,
    r: i32,
    width: i32,
    height: i32,
) {
    let mut ox = ox;
    let mut oy = oy;
    let s = 1i32 << shift;
    let width = width - 1;
    let height = height - 1;
    for y in 0..h {
        let mut vx = ox;
        let mut vy = oy;
        for x in 0..8 {
            let src_x = vx >> 16;
            let src_y = vy >> 16;
            let frac_x = src_x & (s - 1);
            let frac_y = src_y & (s - 1);
            let sx = src_x >> shift;
            let sy = src_y >> shift;
            let mut val: i32;
            if (sx as u32) < width as u32 {
                if (sy as u32) < height as u32 {
                    let index = sx as isize + sy as isize * stride;
                    val = (rd_u8(src, index) * (s - frac_x) + rd_u8(src, index + 1) * frac_x) * (s - frac_y)
                        + (rd_u8(src, index + stride) * (s - frac_x) + rd_u8(src, index + stride + 1) * frac_x) * frac_y
                        + r;
                    val >>= shift * 2;
                } else {
                    let index = sx as isize + rustmpeg_util::av_clip(sy, 0, height) as isize * stride;
                    val = (rd_u8(src, index) * (s - frac_x) + rd_u8(src, index + 1) * frac_x) * s + r;
                    val >>= shift * 2;
                }
            } else if (sy as u32) < height as u32 {
                let index = rustmpeg_util::av_clip(sx, 0, width) as isize + sy as isize * stride;
                val = (rd_u8(src, index) * (s - frac_y) + rd_u8(src, index + stride) * frac_y) * s + r;
                val >>= shift * 2;
            } else {
                let index = rustmpeg_util::av_clip(sx, 0, width) as isize
                    + rustmpeg_util::av_clip(sy, 0, height) as isize * stride;
                val = rd_u8(src, index);
            }
            let o = y as isize * stride + x as isize;
            if o >= 0 && (o as usize) < dst.len() {
                dst[o as usize] = val.clamp(0, 255) as u8;
            }
            vx += dxx;
            vy += dyx;
        }
        ox += dxy;
        oy += dyy;
    }
}

// ============================================================================
// mpeg4videodec.c — sprite / studio motion
// ============================================================================

/// `gmc1_motion()` (`mpeg4videodec.c`, static).
#[allow(clippy::too_many_arguments)]
fn gmc1_motion(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    refp: [&[u8]; 3],
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let width = s.width;
    let height = s.height;
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let slinesize = s.linesize;
    let suvlinesize = s.uvlinesize;
    let swa = s.sprite_warping_accuracy;
    let no_rounding = s.no_rounding;
    let gray = s.gray();
    let emu_fn = s.vdsp.emulated_edge_mc;
    let gmc1 = s.mdsp.gmc1;
    let sprite_offset = s.sprite_offset;

    let mut motion_x = sprite_offset[0][0];
    let mut motion_y = sprite_offset[0][1];
    let mut src_x = mb_x * 16 + (motion_x >> (swa + 1));
    let mut src_y = mb_y * 16 + (motion_y >> (swa + 1));
    motion_x *= 1 << (3 - swa);
    motion_y *= 1 << (3 - swa);
    src_x = rustmpeg_util::av_clip(src_x, -16, width);
    if src_x == width {
        motion_x = 0;
    }
    src_y = rustmpeg_util::av_clip(src_y, -16, height);
    if src_y == height {
        motion_y = 0;
    }

    let linesize = slinesize;
    let uvlinesize = suvlinesize;
    let mut off: isize = src_y as isize * linesize + src_x as isize;
    let mut emu = false;
    if (src_x as u32) >= ffmax(h_edge_pos - 17, 0) as u32
        || (src_y as u32) >= ffmax(v_edge_pos - 17, 0) as u32
    {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (17 * linesize + 17 + 64).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(edge, refp[0], linesize, linesize, 17, 17, src_x, src_y, h_edge_pos, v_edge_pos);
        off = 0;
        emu = true;
    }
    if (motion_x | motion_y) & 7 != 0 {
        let d = if dest_y_off <= dest_y.len() { &mut dest_y[dest_y_off..] } else { &mut [] };
        if emu {
            let edge = &s.sc.edge_emu_buffer;
            gmc1(d, edge, linesize, 16, motion_x & 15, motion_y & 15, 128 - no_rounding);
            let d2 = if dest_y_off + 8 <= dest_y.len() { &mut dest_y[dest_y_off + 8..] } else { &mut [] };
            let p2 = &edge[8..];
            gmc1(d2, p2, linesize, 16, motion_x & 15, motion_y & 15, 128 - no_rounding);
        } else {
            gmc1(d, slice_at(refp[0], off), linesize, 16, motion_x & 15, motion_y & 15, 128 - no_rounding);
            let d2 = if dest_y_off + 8 <= dest_y.len() { &mut dest_y[dest_y_off + 8..] } else { &mut [] };
            gmc1(d2, slice_at(refp[0], off + 8), linesize, 16, motion_x & 15, motion_y & 15, 128 - no_rounding);
        }
    } else {
        let dxy = (((motion_x >> 3) & 1) | ((motion_y >> 2) & 2)) as usize;
        let d = if dest_y_off <= dest_y.len() { &mut dest_y[dest_y_off..] } else { &mut [] };
        if no_rounding != 0 {
            let op = s.hdsp.put_no_rnd_pixels_tab[0][dxy].expect("no_rnd");
            if emu {
                let edge = &s.sc.edge_emu_buffer;
                op(d, edge, linesize, 16);
            } else {
                op(d, slice_at(refp[0], off), linesize, 16);
            }
        } else {
            let op = s.hdsp.put_pixels_tab[0][dxy];
            if emu {
                let edge = &s.sc.edge_emu_buffer;
                op(d, edge, linesize, 16);
            } else {
                op(d, slice_at(refp[0], off), linesize, 16);
            }
        }
    }

    if gray {
        return;
    }

    let mut motion_x = sprite_offset[1][0];
    let mut motion_y = sprite_offset[1][1];
    let mut src_x = mb_x * 8 + (motion_x >> (swa + 1));
    let mut src_y = mb_y * 8 + (motion_y >> (swa + 1));
    motion_x *= 1 << (3 - swa);
    motion_y *= 1 << (3 - swa);
    src_x = rustmpeg_util::av_clip(src_x, -8, width >> 1);
    if src_x == width >> 1 {
        motion_x = 0;
    }
    src_y = rustmpeg_util::av_clip(src_y, -8, height >> 1);
    if src_y == height >> 1 {
        motion_y = 0;
    }
    let offset: isize = src_y as isize * uvlinesize + src_x as isize;
    let mut off = offset;
    if (src_x as u32) >= ffmax((h_edge_pos >> 1) - 9, 0) as u32
        || (src_y as u32) >= ffmax((v_edge_pos >> 1) - 9, 0) as u32
    {
        let edge = &mut s.sc.edge_emu_buffer;
        let need = (9 * uvlinesize + 9 + 64).max(0) as usize;
        if edge.len() < need {
            edge.resize(need, 0);
        }
        emu_fn(edge, refp[1], uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos >> 1, v_edge_pos >> 1);
        off = 0;
    }
    let dcb = if dest_cb_off <= dest_cb.len() { &mut dest_cb[dest_cb_off..] } else { &mut [] };
    if emu {
        let edge = &s.sc.edge_emu_buffer;
        gmc1(dcb, edge, uvlinesize, 8, motion_x & 15, motion_y & 15, 128 - no_rounding);
    } else {
        gmc1(dcb, slice_at(refp[1], off), uvlinesize, 8, motion_x & 15, motion_y & 15, 128 - no_rounding);
    }

    let mut off = offset;
    if (src_x as u32) >= ffmax((h_edge_pos >> 1) - 9, 0) as u32
        || (src_y as u32) >= ffmax((v_edge_pos >> 1) - 9, 0) as u32
    {
        let edge = &mut s.sc.edge_emu_buffer;
        emu_fn(edge, refp[2], uvlinesize, uvlinesize, 9, 9, src_x, src_y, h_edge_pos >> 1, v_edge_pos >> 1);
        off = 0;
    }
    let dcr = if dest_cr_off <= dest_cr.len() { &mut dest_cr[dest_cr_off..] } else { &mut [] };
    if emu {
        let edge = &s.sc.edge_emu_buffer;
        gmc1(dcr, edge, uvlinesize, 8, motion_x & 15, motion_y & 15, 128 - no_rounding);
    } else {
        gmc1(dcr, slice_at(refp[2], off), uvlinesize, 8, motion_x & 15, motion_y & 15, 128 - no_rounding);
    }
}

/// `gmc_motion()` (`mpeg4videodec.c`, static).
#[allow(clippy::too_many_arguments)]
fn gmc_motion(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    refp: [&[u8]; 3],
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let slinesize = s.linesize;
    let suvlinesize = s.uvlinesize;
    let a = s.sprite_warping_accuracy;
    let no_rounding = s.no_rounding;
    let gray = s.gray();
    let h_edge_pos = s.h_edge_pos;
    let v_edge_pos = s.v_edge_pos;
    let gmc = s.mdsp.gmc;
    let sprite_offset = s.sprite_offset;
    let sprite_delta = s.sprite_delta;

    let linesize = slinesize;
    let uvlinesize = suvlinesize;
    let ptr0 = refp[0];

    let ox = sprite_offset[0][0] + sprite_delta[0][0] * mb_x * 16 + sprite_delta[0][1] * mb_y * 16;
    let oy = sprite_offset[0][1] + sprite_delta[1][0] * mb_x * 16 + sprite_delta[1][1] * mb_y * 16;
    let dxx = sprite_delta[0][0];
    let dxy = sprite_delta[0][1];
    let dyx = sprite_delta[1][0];
    let dyy = sprite_delta[1][1];
    let shift = a + 1;
    let r = (1 << (2 * a + 1)) - no_rounding;

    let d = if dest_y_off <= dest_y.len() { &mut dest_y[dest_y_off..] } else { &mut [] };
    gmc(d, ptr0, linesize, 16, ox, oy, dxx, dxy, dyx, dyy, shift, r, h_edge_pos, v_edge_pos);
    let d2 = if dest_y_off + 8 <= dest_y.len() { &mut dest_y[dest_y_off + 8..] } else { &mut [] };
    gmc(d2, ptr0, linesize, 16, ox + dxx * 8, oy + dyx * 8, dxx, dxy, dyx, dyy, shift, r, h_edge_pos, v_edge_pos);

    if gray {
        return;
    }

    let ox = sprite_offset[1][0] + sprite_delta[0][0] * mb_x * 8 + sprite_delta[0][1] * mb_y * 8;
    let oy = sprite_offset[1][1] + sprite_delta[1][0] * mb_x * 8 + sprite_delta[1][1] * mb_y * 8;
    let hw = (h_edge_pos + 1) >> 1;
    let vh = (v_edge_pos + 1) >> 1;
    let dcb = if dest_cb_off <= dest_cb.len() { &mut dest_cb[dest_cb_off..] } else { &mut [] };
    gmc(dcb, refp[1], uvlinesize, 8, ox, oy, dxx, dxy, dyx, dyy, shift, r, hw, vh);
    let dcr = if dest_cr_off <= dest_cr.len() { &mut dest_cr[dest_cr_off..] } else { &mut [] };
    gmc(dcr, refp[2], uvlinesize, 8, ox, oy, dxx, dxy, dyx, dyy, shift, r, hw, vh);
}

/// `ff_mpeg4_mcsel_motion()` (`mpeg4videodec.c`).
#[allow(clippy::too_many_arguments)]
fn ff_mpeg4_mcsel_motion(
    s: &mut MpegEncContext,
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    refp: [&[u8]; 3],
) {
    if s.real_sprite_warping_points == 1 {
        gmc1_motion(s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off, refp);
    } else {
        gmc_motion(s, dest_y, dest_cb, dest_cr, dest_y_off, dest_cb_off, dest_cr_off, refp);
    }
}

/// `ff_mpeg4_decode_studio()` (`mpeg4videodec.c`).
///
/// Documented limit: the >8-bit studio profile keeps its coefficients in
/// `int32_t block32[12][64]` upstream; this port stores the `i16` view used by
/// the shared `idsp.idct_put` signature (the MPEG-4 studio decoder installs an
/// int32-aware IDCT through `idsp`).  The DPCM copy paths are exact.
#[allow(clippy::too_many_arguments)]
fn ff_mpeg4_decode_studio(
    s: &mut MpegEncContext,
    dest_y_off: usize,
    dest_cb_off: usize,
    dest_cr_off: usize,
    block_size: i32,
    uvlinesize: i32,
    dct_linesize: i32,
    dct_offset: i32,
) {
    let act_block_size = block_size * 2;
    let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
    let mut c = cur.borrow_mut();
    let (p0, p1, p2) = frame_planes_mut(&mut c.f);
    let idct_put = s.idsp.idct_put;
    let interlaced_dct = s.interlaced_dct;
    let chroma_x_shift = s.chroma_x_shift;
    let chroma_y_shift = s.chroma_y_shift;
    let lowres = s.lowres();

    if s.dpcm_direction == 0 {
        let ls = dct_linesize as isize;
        let off = dct_offset;
        let abs = act_block_size as usize;
        let mut b;
        b = s.block32[0].clone(); idct_put(&mut p0[dest_y_off..], ls, &mut b);
        b = s.block32[1].clone(); idct_put(&mut p0[dest_y_off + abs..], ls, &mut b);
        b = s.block32[2].clone(); idct_put(&mut p0[dest_y_off + off as usize..], ls, &mut b);
        b = s.block32[3].clone(); idct_put(&mut p0[dest_y_off + off as usize + abs..], ls, &mut b);
        let ls = (uvlinesize as isize) << interlaced_dct;
        let off = if interlaced_dct != 0 { uvlinesize } else { uvlinesize * block_size };
        b = s.block32[4].clone(); idct_put(&mut p1[dest_cb_off..], ls, &mut b);
        b = s.block32[5].clone(); idct_put(&mut p2[dest_cr_off..], ls, &mut b);
        b = s.block32[6].clone(); idct_put(&mut p1[dest_cb_off + off as usize..], ls, &mut b);
        b = s.block32[7].clone(); idct_put(&mut p2[dest_cr_off + off as usize..], ls, &mut b);
        if chroma_x_shift == 0 {
            b = s.block32[8].clone(); idct_put(&mut p1[dest_cb_off + abs..], ls, &mut b);
            b = s.block32[9].clone(); idct_put(&mut p2[dest_cr_off + abs..], ls, &mut b);
            b = s.block32[10].clone(); idct_put(&mut p1[dest_cb_off + abs + off as usize..], ls, &mut b);
            b = s.block32[11].clone(); idct_put(&mut p2[dest_cr_off + abs + off as usize..], ls, &mut b);
        }
    } else if s.dpcm_direction == 1 {
        let dest: [&mut [u8]; 3] = [p0, p1, p2];
        let linesize = [dct_linesize, uvlinesize, uvlinesize];
        let offs = [dest_y_off, dest_cb_off, dest_cr_off];
        for i in 0..3 {
            let src = &s.dpcm_macroblock[i];
            let vsub = if i != 0 { chroma_y_shift } else { 0 };
            let hsub = if i != 0 { chroma_x_shift } else { 0 };
            let step = 1i32 << lowres;
            let mut idx = offs[i];
            let rows = 16 >> (vsub + lowres);
            let cols = 16 >> (hsub + lowres);
            for _h in 0..rows {
                let mut si = 0usize;
                for w in 0..cols {
                    let o = idx + w as usize * 2;
                    if o + 1 < dest[i].len() {
                        let v = src[si];
                        dest[i][o] = (v & 0xff) as u8;
                        dest[i][o + 1] = (v >> 8) as u8;
                    }
                    si += step as usize;
                }
                idx += (linesize[i] / 2) as usize;
            }
        }
    } else {
        debug_assert!(s.dpcm_direction == -1);
        let dest: [&mut [u8]; 3] = [p0, p1, p2];
        let linesize = [dct_linesize, uvlinesize, uvlinesize];
        let offs = [dest_y_off, dest_cb_off, dest_cr_off];
        for i in 0..3 {
            let src = &s.dpcm_macroblock[i];
            let vsub = if i != 0 { chroma_y_shift } else { 0 };
            let hsub = if i != 0 { chroma_x_shift } else { 0 };
            let step = 1i32 << lowres;
            let rows = 16 >> (vsub + lowres);
            let cols = 16 >> (hsub + lowres);
            let mut di = offs[i] + (linesize[i] / 2) as usize * (rows - 1) as usize;
            let mut si_base = 0usize;
            for _h in 0..rows {
                let mut si = si_base;
                for w in (0..cols).rev() {
                    let o = di + w as usize * 2;
                    if o + 1 < dest[i].len() {
                        let v = src[si];
                        dest[i][o] = (v & 0xff) as u8;
                        dest[i][o + 1] = (v >> 8) as u8;
                    }
                    si += step as usize;
                }
                si_base += step as usize * (16 >> hsub) as usize;
                di = di.saturating_sub((linesize[i] / 2) as usize);
            }
        }
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, avcodec_open2, AVCodecHandle};
    use rustmpeg_codec_core::codec_id::{
        AV_CODEC_ID_H263, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVMEDIA_TYPE_VIDEO,
    };
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::mpegutils::{
        is_16x16, is_8x8, is_intra, is_skip, MB_TYPE_16X16, MB_TYPE_FORWARD_MV, MB_TYPE_SKIP,
    };
    use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
    use rustmpeg_util::video_enc_params::AVVideoEncParams;
    use rustmpeg_util::{AVFrame, AVPacket};

    /// `ff_mpv_frame_start` wrapper (clones the avctx handle first).
    fn frame_start(s: &mut MpegEncContext) {
        let avctx = s.avctx.clone();
        assert_eq!(ff_mpv_frame_start(s, avctx), 0);
    }

    /// Minimal decoder instance so `avcodec_open2` sets `avctx->internal`
    /// (required by `ff_get_buffer` -> `ff_decode_frame_props`).
    struct DummyDecoder {
        codec_id: i32,
    }
    impl Decoder for DummyDecoder {
        fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
            Ok(())
        }
        fn send_packet(&mut self, _packet: Option<&AVPacket>) -> Result<(), i32> {
            Ok(())
        }
        fn receive_frame(&mut self) -> Result<AVFrame, i32> {
            Err(AVERROR_EAGAIN)
        }
        fn codec_id(&self) -> i32 {
            self.codec_id
        }
        fn name(&self) -> &'static str {
            "mpegvideo_test_dummy"
        }
    }

    /// Build an *open* decoder `AVCodecContext` for the test harness.
    fn test_avctx(codec_id: i32, w: i32, h: i32, fmt: i32) -> Rc<RefCell<AVCodecContext>> {
        let mut ctx = avcodec_alloc_context3(None);
        ctx.coded_width = w;
        ctx.coded_height = h;
        ctx.set_width_height(w, h);
        ctx.set_pix_fmt(fmt);
        let handle = AVCodecHandle::from_decoder(Box::new(DummyDecoder { codec_id }));
        avcodec_open2(&mut ctx, Some(handle), None).expect("avcodec_open2");
        Rc::new(RefCell::new(ctx))
    }

    /// A fully initialised decoder context (ff_mpv_decode_init + ff_mpv_common_init).
    fn new_s(codec_id: i32, w: i32, h: i32, fmt: i32) -> MpegEncContext {
        let avctx = test_avctx(codec_id, w, h, fmt);
        let mut s = MpegEncContext::new(avctx);
        s.codec_id = codec_id;
        s.width = w;
        s.height = h;
        s.out_format = if codec_id == AV_CODEC_ID_MPEG1VIDEO || codec_id == AV_CODEC_ID_MPEG2VIDEO {
            FMT_MPEG1
        } else {
            FMT_H263
        };
        s.dct_unquantize_intra = Some(dct_unquantize_mpeg1_intra);
        s.dct_unquantize_inter = Some(dct_unquantize_mpeg1_inter);
        for i in 0..64 {
            s.intra_matrix[i] = MPEG1_INTRA_MATRIX[i];
            s.chroma_intra_matrix[i] = MPEG1_INTRA_MATRIX[i];
            s.inter_matrix[i] = 16;
            s.chroma_inter_matrix[i] = 16;
        }
        let avctx = s.avctx.clone();
        assert_eq!(ff_mpv_decode_init(&mut s, avctx), 0);
        assert_eq!(ff_mpv_common_init(&mut s), 0);
        s
    }

    /// `dct_unquantize_mpeg1_intra_c` (mpegvideo_unquantize.c) — test oracle.
    fn dct_unquantize_mpeg1_intra(s: &MpegEncContext, block: &mut [i16; 64], n: i32, qscale: i32) {
        let n_coeffs = s.block_last_index[n as usize];
        let dc = if n < 4 { s.y_dc_scale } else { s.c_dc_scale };
        block[0] = block[0].wrapping_mul(dc as i16);
        for i in 1..=n_coeffs {
            let j = s.intra_scantable.permutated[i as usize] as usize;
            let mut level = block[j] as i32;
            if level != 0 {
                if level < 0 {
                    level = -level;
                    level = (level * qscale * s.intra_matrix[j] as i32) >> 3;
                    level = (level - 1) | 1;
                    level = -level;
                } else {
                    level = (level * qscale * s.intra_matrix[j] as i32) >> 3;
                    level = (level - 1) | 1;
                }
                block[j] = level as i16;
            }
        }
    }

    /// `dct_unquantize_mpeg1_inter_c` (mpegvideo_unquantize.c) — test oracle.
    fn dct_unquantize_mpeg1_inter(s: &MpegEncContext, block: &mut [i16; 64], n: i32, qscale: i32) {
        let _ = n;
        let n_coeffs = s.block_last_index[0];
        for i in 0..=n_coeffs {
            let j = s.intra_scantable.permutated[i as usize] as usize;
            let mut level = block[j] as i32;
            if level != 0 {
                if level < 0 {
                    level = -level;
                    level = (((level << 1) + 1) * qscale * s.inter_matrix[j] as i32) >> 4;
                    level = (level - 1) | 1;
                    level = -level;
                } else {
                    level = (((level << 1) + 1) * qscale * s.inter_matrix[j] as i32) >> 4;
                    level = (level - 1) | 1;
                }
                block[j] = level as i16;
            }
        }
    }

    const MPEG1_INTRA_MATRIX: [u16; 64] = [
        8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34,
        38, 22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35,
        40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
    ];

    /// Extract the current picture's planes as (data, stride) copies.
    fn cur_planes_copy(s: &MpegEncContext) -> (Vec<u8>, Vec<u8>, Vec<u8>, [isize; 3]) {
        let cur = s.cur_pic.ptr.as_ref().expect("cur_pic");
        let c = cur.borrow();
        let (p0, p1, p2) = frame_planes(&c.f);
        (
            p0.to_vec(),
            p1.to_vec(),
            p2.to_vec(),
            [c.f.linesize[0] as isize, c.f.linesize[1] as isize, c.f.linesize[2] as isize],
        )
    }

    /// Fill a picture's planes with a deterministic pattern.
    fn fill_pic(pic: &PicRef, seed: u32) {
        let mut p = pic.borrow_mut();
        let ls = [p.f.linesize[0] as usize, p.f.linesize[1] as usize, p.f.linesize[2] as usize];
        let (p0, p1, p2) = frame_planes_mut(&mut p.f);
        for (plane, data) in [p0, p1, p2].into_iter().enumerate() {
            let l = ls[plane];
            for y in 0..data.len() / l.max(1) {
                for x in 0..l {
                    let o = y * l + x;
                    if o < data.len() {
                        data[o] = (seed.wrapping_add((o * 2654435761) as u32) >> 13) as u8;
                    }
                }
            }
        }
    }

    #[test]
    fn ff_h263_round_chroma_matches_c() {
        // h263_chroma_roundtab[x & 0xf] + (x >> 3), roundtab =
        // {0,0,0,1,1,1,1,1,0,0,0,0,0,0,1,1}
        let cases = [
            (0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (9, 1),
            (10, 1), (11, 1), (12, 1), (13, 1), (14, 2), (15, 2), (16, 2), (17, 2), (24, 3),
            (-1, 0), (-8, -1), (-16, -2),
        ];
        for (x, want) in cases {
            assert_eq!(ff_h263_round_chroma(x), want, "x={x}");
        }
    }

    #[test]
    fn h264_chroma_mc1_matches_scalar() {
        // Independent bilinear reference for the 1-wide chroma MC.
        fn scalar_put(dst: &mut [u8], src: &[u8], stride: isize, h: i32, x: i32, y: i32) {
            let a = (8 - x) * (8 - y);
            let b = x * (8 - y);
            let c = (8 - x) * y;
            let d = x * y;
            let at = |idx: isize| -> i32 {
                if idx >= 0 && (idx as usize) < src.len() {
                    src[idx as usize] as i32
                } else {
                    0
                }
            };
            for i in 0..h as isize {
                let v = if d != 0 {
                    a * at(i * stride)
                        + b * at(i * stride + 1)
                        + c * at((i + 1) * stride)
                        + d * at((i + 1) * stride + 1)
                } else if b + c != 0 {
                    let e = b + c;
                    let step = if c != 0 { stride } else { 1 };
                    a * at(i * stride) + e * at(i * stride + step)
                } else {
                    a * at(i * stride)
                };
                dst[(i * stride) as usize] = (((v + 32) >> 6).clamp(0, 255)) as u8;
            }
        }
        let stride = 16isize;
        let mut src = vec![0u8; 20 * 20];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i * 7 + 3) as u8;
        }
        for x in 0..8 {
            for y in 0..8 {
                // 8 rows at `stride` bytes each.
                let mut d1 = vec![0u8; 8 * 16];
                let mut d2 = vec![0u8; 8 * 16];
                put_h264_chroma_mc1(&mut d1, &src, stride, 8, x, y);
                scalar_put(&mut d2, &src, stride, 8, x, y);
                assert_eq!(d1, d2, "put x={x} y={y}");
            }
        }
    }

    #[test]
    fn color_frame_and_linesize() {
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 32, 32, AV_PIX_FMT_YUV420P);
        frame_start(&mut s);
        let cur = s.cur_pic.ptr.clone().unwrap();
        {
            let mut p = cur.borrow_mut();
            color_frame(&mut p.f, 0x80);
        }
        let (p0, p1, p2, ls) = cur_planes_copy(&s);
        // The visible region is at the plane origin, rows `ls` apart.
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(p0[y * ls[0] as usize + x], 0x80, "luma {x},{y}");
            }
        }
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(p1[y * ls[1] as usize + x], 0x80, "cb {x},{y}");
                assert_eq!(p2[y * ls[2] as usize + x], 0x80, "cr {x},{y}");
            }
        }

        // ff_mpv_pic_check_linesize: matching strides OK, mismatch rejected.
        let f = cur.borrow();
        let mut ls = 0isize;
        let mut uvs = 0isize;
        assert_eq!(
            ff_mpv_pic_check_linesize(None, &f.f, &mut ls, &mut uvs),
            0
        );
        assert_eq!(ls, f.f.linesize[0] as isize);
        drop(f);
        let mut bad = 1isize;
        let f = cur.borrow();
        assert_eq!(
            ff_mpv_pic_check_linesize(None, &f.f, &mut bad, &mut uvs),
            AVERROR_PATCHWELCOME
        );
        drop(f);
        ff_mpv_frame_end(&mut s);
    }

    #[test]
    fn ff_init_scantable_and_idct_init() {
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 16, 16, AV_PIX_FMT_YUV420P);
        // Identity idct permutation: permutated == the scan order itself.
        let zz = crate::mathtables::FF_ZIGZAG_DIRECT;
        for i in 0..64 {
            assert_eq!(s.intra_scantable.permutated[i], zz[i]);
            assert_eq!(s.inter_scantable.permutated[i], zz[i]);
        }
        // raster_end is the running max of the permutated scan.
        let mut end = 0u8;
        for i in 0..64 {
            end = end.max(s.intra_scantable.permutated[i]);
            assert_eq!(s.intra_scantable.raster_end[i], end);
        }
        // alternate scan path
        s.alternate_scan = 1;
        ff_mpv_idct_init(&mut s);
        assert_eq!(
            s.intra_scantable.permutated[1],
            crate::mpeg12_tables::ALTERNATE_VERTICAL_SCAN[1]
        );
    }

    #[test]
    fn export_qp_table_side_data() {
        let mut s = new_s(AV_CODEC_ID_MPEG2VIDEO, 32, 32, AV_PIX_FMT_YUV420P);
        frame_start(&mut s);
        // export_side_data = AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS (1 << 2)
        s.avctx.borrow_mut().set_option_int("export_side_data", 1 << 2);
        let cur = s.cur_pic.ptr.clone().unwrap();
        let mut frame;
        {
            let c = cur.borrow();
            frame = c.f.clone();
        }
        // qscale_table[mb_xy] = qscale for two MBs
        {
            let mut c = cur.borrow_mut();
            let qoff = c.qscale_table;
            c.qscale_table_base[qoff + 0] = 5;
            c.qscale_table_base[qoff + 1] = 7;
        }
        let ret = ff_mpv_export_qp_table(&s, &mut frame, &cur.borrow(), FF_MPV_QSCALE_TYPE_MPEG1);
        assert_eq!(ret, 0);
        let sd = rustmpeg_util::av_frame_get_side_data(&frame, rustmpeg_util::frame::frame_side_data::VIDEO_ENC_PARAMS)
            .expect("video enc params side data");
        let data = sd.data();
        let params = AVVideoEncParams::from_bytes(data).expect("params");
        assert_eq!(params.type_, video_enc_params_type::MPEG2);
        assert_eq!(params.nb_blocks, 4);
        let b0 = av_video_enc_params_block(data, 0).unwrap();
        assert_eq!((b0.src_x, b0.src_y, b0.w, b0.h), (0, 0, 16, 16));
        assert_eq!(b0.delta_qp, 5 * 2); // MPEG1 mult = 2
        let b1 = av_video_enc_params_block(data, 1).unwrap();
        assert_eq!(b1.delta_qp, 7 * 2);
        let b2 = av_video_enc_params_block(data, 2).unwrap();
        assert_eq!((b2.src_x, b2.src_y), (0, 16));
        ff_mpv_frame_end(&mut s);
    }

    #[test]
    fn lifecycle_ipb_and_flush() {
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 32, 32, AV_PIX_FMT_YUV420P);
        // I frame
        s.pict_type = AV_PICTURE_TYPE_I;
        frame_start(&mut s);
        assert!(s.cur_pic.ptr.is_some());
        assert_eq!(s.cur_pic.reference, 1);
        {
            let c = s.cur_pic.ptr.as_ref().unwrap().borrow();
            assert_eq!(c.f.flags & AV_FRAME_FLAG_KEY, AV_FRAME_FLAG_KEY);
            assert_eq!(c.f.pict_type, AV_PICTURE_TYPE_I);
        }
        ff_mpv_frame_end(&mut s);
        // P frame: last_pic should now be the I picture, next_pic the P.
        s.pict_type = 2; // AV_PICTURE_TYPE_P
        frame_start(&mut s);
        assert!(s.last_pic.ptr.is_some());
        assert!(s.next_pic.ptr.is_some());
        assert_eq!(s.cur_pic.reference, 1);
        ff_mpv_frame_end(&mut s);
        // B frame: non-reference, and dummy last/next handling.
        s.pict_type = AV_PICTURE_TYPE_B;
        frame_start(&mut s);
        assert_eq!(s.cur_pic.reference, 0);
        ff_mpv_frame_end(&mut s);
        // flush resets
        ff_mpeg_flush(&mut s);
        assert!(s.cur_pic.ptr.is_none());
        assert!(s.last_pic.ptr.is_none());
        assert!(s.next_pic.ptr.is_none());
        assert_eq!(s.mb_x, 0);
        assert_eq!(s.mb_y, 0);
        assert_eq!(s.pp_time, 0);
    }

    #[test]
    fn reconstruct_intra_dc_only() {
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 16, 16, AV_PIX_FMT_YUV420P);
        s.pict_type = AV_PICTURE_TYPE_I;
        frame_start(&mut s);
        // one MB, DC-only luma block: DC = 100, qscale = 1, y_dc_scale = 8
        s.mb_x = 0;
        s.mb_y = 0;
        s.mb_intra = 1;
        s.qscale = 1;
        s.chroma_qscale = 1;
        s.y_dc_scale = 8;
        s.c_dc_scale = 8;
        ff_init_block_index(&mut s);
        // MPEG-1/2: the decoder pre-dequantises (block[0] *= y_dc_scale) and
        // reconstruct_mb runs idct_put only.  DC = 100 * 8 = 800.
        let mut block = [[0i16; 64]; 12];
        block[0][0] = 100 * 8;
        s.block_last_index = [-1; 12];
        s.block_last_index[0] = 0;
        s.block_last_index[4] = 0;
        s.block_last_index[5] = 0;
        block[4][0] = 100 * 8;
        block[5][0] = 100 * 8;
        ff_mpv_reconstruct_mb(&mut s, &mut block);
        let (p0, p1, p2, ls) = cur_planes_copy(&s);
        // The IDCT of a DC-only block is a constant plane.  Compute the
        // expected constant with the same simple IDCT the codec-core installs
        // (independent call, verifying our dest offset / block plumbing).
        let mut e0 = vec![0u8; p0.len()];
        let mut e1 = vec![0u8; p1.len()];
        let mut e2 = vec![0u8; p2.len()];
        let idct_put = s.idsp.idct_put;
        let mut b0 = block[0];
        idct_put(&mut e0[s.dest[0]..], ls[0], &mut b0);
        let mut b4 = block[4];
        idct_put(&mut e1[s.dest[1]..], ls[1], &mut b4);
        let mut b5 = block[5];
        idct_put(&mut e2[s.dest[2]..], ls[2], &mut b5);
        // compare the 16x16 luma + 8x8 chroma regions
        for y in 0..16 {
            for x in 0..16 {
                let o = y * ls[0] as usize + x;
                assert_eq!(p0[o], e0[o], "luma {x},{y}");
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                let o = y * ls[1] as usize + x;
                assert_eq!(p1[o], e1[o]);
                let o = y * ls[2] as usize + x;
                assert_eq!(p2[o], e2[o]);
            }
        }
        // The DC-only block 0 (8x8) is a constant region.
        let v = p0[s.dest[0]];
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(p0[y * ls[0] as usize + x], v);
            }
        }
        ff_mpv_frame_end(&mut s);
    }

    #[test]
    fn reconstruct_inter_motion_16x16() {
        // P frame: reference = last picture (pattern), MV = (0,0), no residue.
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 32, 32, AV_PIX_FMT_YUV420P);
        s.pict_type = AV_PICTURE_TYPE_I;
        frame_start(&mut s);
        // fill the I picture with a pattern
        {
            let cur = s.cur_pic.ptr.clone().unwrap();
            fill_pic(&cur, 12345);
        }
        ff_mpv_frame_end(&mut s);
        // P frame at mb (1,0): MV (0,0) => copies the reference MB.
        s.pict_type = 2;
        frame_start(&mut s);
        s.mb_x = 1;
        s.mb_y = 0;
        s.mb_intra = 0;
        s.mv_dir = MV_DIR_FORWARD;
        s.mv_type = MV_TYPE_16X16;
        s.mv = [[[0; 2]; 4]; 2];
        s.no_rounding = 0;
        s.qscale = 1;
        s.chroma_qscale = 1;
        s.block_last_index = [-1; 12];
        ff_init_block_index(&mut s);
        let mut block = [[0i16; 64]; 12];
        ff_mpv_reconstruct_mb(&mut s, &mut block);
        let (p0, p1, p2, ls) = cur_planes_copy(&s);
        // reference MB (1,0) of the I picture: byte offset 16 in the plane.
        let cur = s.cur_pic.ptr.clone().unwrap();
        let last = s.last_pic.ptr.clone().unwrap();
        let (r0, r1, r2, rls) = {
            let c = last.borrow();
            let (a, b, cc) = frame_planes(&c.f);
            (a.to_vec(), b.to_vec(), cc.to_vec(), [c.f.linesize[0] as usize, c.f.linesize[1] as usize, c.f.linesize[2] as usize])
        };
        let _ = cur;
        for y in 0..16 {
            for x in 0..16 {
                let o = y * ls[0] as usize + 16 + x;
                let ro = y * rls[0] + 16 + x;
                assert_eq!(p0[o], r0[ro], "luma {x},{y}");
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                let o = y * ls[1] as usize + 8 + x;
                let ro = y * rls[1] + 8 + x;
                assert_eq!(p1[o], r1[ro]);
                let o = y * ls[2] as usize + 8 + x;
                let ro = y * rls[2] + 8 + x;
                assert_eq!(p2[o], r2[ro]);
            }
        }
        ff_mpv_frame_end(&mut s);
    }

    #[test]
    fn lowres_motion_16x16_matches_scalar() {
        // MPV_motion_lowres with MV (0,0) copies the reference (dxy = 0).
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 32, 32, AV_PIX_FMT_YUV420P);
        s.avctx.borrow_mut().set_option_int("lowres", 1);
        // re-init idsp for lowres
        ff_mpv_idct_init(&mut s);
        s.pict_type = AV_PICTURE_TYPE_I;
        frame_start(&mut s);
        {
            let cur = s.cur_pic.ptr.clone().unwrap();
            fill_pic(&cur, 999);
        }
        ff_mpv_frame_end(&mut s);
        s.pict_type = 2;
        frame_start(&mut s);
        s.mb_x = 0;
        s.mb_y = 0;
        s.mv_dir = MV_DIR_FORWARD;
        s.mv_type = MV_TYPE_16X16;
        s.mv = [[[0; 2]; 4]; 2];
        s.quarter_sample = 0;
        let put_op = s.h264chroma.put_h264_chroma_pixels_tab;
        let dest = s.dest;
        // mpv_motion_lowres borrows cur_pic / last_pic internally.
        mpv_motion_lowres(
            &mut s,
            dest[0], dest[1], dest[2], 0, RefPic::Last, put_op,
        );
        let (p0, _p1, _p2, ls) = cur_planes_copy(&s);
        let last = s.last_pic.ptr.clone().unwrap();
        let l = last.borrow();
        let (r0, _r1, _r2) = frame_planes(&l.f);
        // lowres=1 => block_s = 4, the MB is 8x8 luma.  MV(0,0) copies ref.
        for y in 0..8 {
            for x in 0..8 {
                let o = y * ls[0] as usize + x;
                let ro = y * ls[0] as usize + x;
                assert_eq!(p0[o], r0[ro], "lowres {x},{y}");
            }
        }
        ff_mpv_frame_end(&mut s);
    }

    #[test]
    fn gmc_kernels_match_scalar() {
        // gmc1_c: translational GMC.  With x16=y16=0 it is a straight copy.
        let stride = 16isize;
        let mut src = vec![0u8; 20 * 20];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i * 13 + 5) as u8;
        }
        let mut dst = vec![0u8; 8 * 16];
        gmc1_c(&mut dst, &src, stride, 8, 0, 0, 128);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(dst[y * 16 + x], src[y * 16 + x]);
            }
        }
        // gmc1_c with x16=16,y16=0: A=0,B=256,C=0,D=0 -> (256*src[1]+128)>>8
        // = src[1] (a full one-pixel left shift).
        let mut dst2 = vec![0u8; 8 * 16];
        gmc1_c(&mut dst2, &src, stride, 8, 16, 0, 128);
        for y in 0..8 {
            for x in 0..8 {
                let want = src[y * 16 + x + 1];
                assert_eq!(dst2[y * 16 + x], want, "gmc1 shift {x},{y}");
            }
        }
    }

    #[test]
    fn mspel_kernels_copy() {
        // mc00 is a straight 8x8 copy.
        let stride = 16usize;
        let mut src = vec![0u8; 20 * 20];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i * 3 + 1) as u8;
        }
        let mut dst = vec![0u8; 8 * 16];
        put_mspel8_mc00_c(&mut dst, 0, stride, &src, 0, stride);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(dst[y * 16 + x], src[y * 16 + x]);
            }
        }
        // mc20 (horizontal halfpel): 9*(src[x]+src[x+1]) - (src[x-1]+src[x+2]).
        let mut dst2 = vec![0u8; 8 * 16];
        put_mspel8_mc20_c(&mut dst2, 0, stride, &src, 0, stride);
        let at = |idx: usize| -> i32 {
            if idx < src.len() {
                src[idx] as i32
            } else {
                0
            }
        };
        for y in 0..8 {
            for x in 0..8 {
                let base = y * 16 + x;
                let a = at(base);
                let b = at(base + 1);
                let c = at(base.wrapping_sub(1));
                let d = at(base + 2);
                let want = ((9 * (a + b) - (c + d) + 8) >> 4).clamp(0, 255) as u8;
                assert_eq!(dst2[y * 16 + x], want, "mc20 {x},{y}");
            }
        }
    }

    #[test]
    fn draw_horiz_band_and_debug_info() {
        // draw_horiz_band with no callback is a no-op (must not panic).
        let mut s = new_s(AV_CODEC_ID_MPEG1VIDEO, 32, 32, AV_PIX_FMT_YUV420P);
        s.pict_type = AV_PICTURE_TYPE_I;
        frame_start(&mut s);
        ff_mpeg_draw_horiz_band(&mut s, 0, 16);
        ff_mpv_frame_end(&mut s);

        // ff_print_debug_info2 with the debug flags set must not panic.
        let cur = s.cur_pic.ptr.clone().unwrap();
        let mut frame;
        {
            let c = cur.borrow();
            frame = c.f.clone();
        }
        s.avctx.borrow_mut().set_option_int("debug", FF_DEBUG_QP | FF_DEBUG_MB_TYPE);
        {
            let c = cur.borrow();
            let mb_type = &c.mb_type_base[c.mb_type..];
            let qscale = &c.qscale_table_base[c.qscale_table..];
            ff_print_debug_info2(
                &s.avctx.borrow(),
                &mut frame,
                mb_type,
                qscale,
                &c.motion_val_base[0][c.motion_val[0]..],
                &c.motion_val_base[1][c.motion_val[1]..],
                c.mb_width,
                c.mb_height,
                c.mb_stride,
                0,
            );
        }
        // MVS export side data
        s.avctx.borrow_mut().set_option_int("export_side_data", AV_CODEC_EXPORT_DATA_MVS as i64);
        {
            let c = cur.borrow();
            let mb_type = &c.mb_type_base[c.mb_type..];
            let qscale = &c.qscale_table_base[c.qscale_table..];
            ff_print_debug_info2(
                &s.avctx.borrow(),
                &mut frame,
                mb_type,
                qscale,
                &c.motion_val_base[0][c.motion_val[0]..],
                &c.motion_val_base[1][c.motion_val[1]..],
                c.mb_width,
                c.mb_height,
                c.mb_stride,
                0,
            );
        }
        let _ = is_16x16(MB_TYPE_16X16) && is_8x8(0) && is_intra(0) && is_skip(MB_TYPE_SKIP);
        let _ = MB_TYPE_FORWARD_MV;
    }

    #[test]
    fn mpeg12_444_and_422_chroma_shifts() {
        let mut s = new_s(AV_CODEC_ID_MPEG2VIDEO, 16, 16, AV_PIX_FMT_YUV444P);
        assert_eq!(s.chroma_x_shift, 0);
        assert_eq!(s.chroma_y_shift, 0);
        frame_start(&mut s);
        s.pict_type = AV_PICTURE_TYPE_I;
        s.mb_x = 0;
        s.mb_y = 0;
        s.mb_intra = 1;
        s.qscale = 1;
        s.chroma_qscale = 1;
        s.y_dc_scale = 8;
        s.c_dc_scale = 8;
        ff_init_block_index(&mut s);
        let mut block = [[0i16; 64]; 12];
        s.block_last_index = [-1; 12];
        for i in 0..12 {
            block[i][0] = 50;
            s.block_last_index[i] = 0;
        }
        ff_mpv_reconstruct_mb(&mut s, &mut block);
        let (p0, p1, p2, _) = cur_planes_copy(&s);
        assert!(p0.iter().take(16 * 16).any(|&v| v != 0));
        assert!(p1.iter().take(16 * 16).any(|&v| v != 0));
        assert!(p2.iter().take(16 * 16).any(|&v| v != 0));
        ff_mpv_frame_end(&mut s);
    }

    #[test]
    fn h263_out_format_reconstruct_inter() {
        // H.263 (FMT_H263) uses dct_unquantize_inter + add.
        let mut s = new_s(AV_CODEC_ID_H263, 32, 32, AV_PIX_FMT_YUV420P);
        s.pict_type = AV_PICTURE_TYPE_I;
        frame_start(&mut s);
        {
            let cur = s.cur_pic.ptr.clone().unwrap();
            fill_pic(&cur, 777);
        }
        ff_mpv_frame_end(&mut s);
        s.pict_type = 2;
        frame_start(&mut s);
        s.mb_x = 0;
        s.mb_y = 0;
        s.mb_intra = 0;
        s.mv_dir = MV_DIR_FORWARD;
        s.mv_type = MV_TYPE_16X16;
        s.mv = [[[0; 2]; 4]; 2];
        s.no_rounding = 0;
        s.qscale = 2;
        s.chroma_qscale = 2;
        s.block_last_index = [-1; 12];
        ff_init_block_index(&mut s);
        let mut block = [[0i16; 64]; 12];
        // one non-zero AC coefficient in block 0
        block[0][1] = 3;
        s.block_last_index[0] = 1;
        ff_mpv_reconstruct_mb(&mut s, &mut block);
        let (p0, _p1, _p2, ls) = cur_planes_copy(&s);
        // output must differ from the pure copy (residue added)
        let last = s.last_pic.ptr.clone().unwrap();
        let l = last.borrow();
        let (r0, _, _) = frame_planes(&l.f);
        let mut ndiff = 0;
        for y in 0..16 {
            for x in 0..16 {
                let o = y * ls[0] as usize + x;
                if p0[o] != r0[o] {
                    ndiff += 1;
                }
            }
        }
        assert!(ndiff > 0, "H.263 inter residue must change pixels");
        ff_mpv_frame_end(&mut s);
    }
}
