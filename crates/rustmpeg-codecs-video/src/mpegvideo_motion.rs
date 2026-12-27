//! `libavcodec/mpegvideo_motion.c` (`FFmpeg release/9.1`) — literal port of
//! the `MPEG-1/2/4`, `H.261`, `H.263`, `WMV2` motion-compensation dispatch.
//!
//! # Coverage
//!
//! Every function defined by the C file, in source order:
//!
//! * [`hpel_motion`] — half-pel block copy with edge emulation.
//! * [`mpeg_motion_internal`] — the shared frame/field/16x8 luma+chroma MC
//!   core (the `FMT_H263` / `FMT_H261` / `FMT_MPEG1` chroma-MV derivations,
//!   the `FF_BUG_HPEL_CHROMA` / `FF_BUG_IEDGE` workarounds, field selects).
//! * [`mpeg_motion`], [`mpeg_motion_field`] — the `is_mpeg12` dispatchers.
//! * [`put_obmc`], [`obmc_motion`] — H.263+ overlapped block MC.
//! * [`qpel_motion`] — quarter-pel MC (incl. `FF_BUG_QPEL_CHROMA{,2}`).
//! * [`chroma_4mv_motion`] — H.263 4MV chroma MC with `ff_h263_round_chroma`.
//! * [`prefetch_motion`], [`apply_obmc`], [`apply_8x8`].
//! * [`mpv_motion_internal`] — the `MV_TYPE_{16X16,8X8,FIELD,16X8,DMV}` switch.
//! * [`ff_mpv_motion`] — the public entry point.
//!
//! # Mapping onto the local model
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C raw-pointer model is
//! replaced by slices plus explicit coordinates:
//!
//! * C `uint8_t *dest_y/dest_cb/dest_cr` become `&mut [u8]` slices whose
//!   first byte is the visible `(0, 0)` pixel of the current picture. Row
//!   `r`, column `c` is byte `r * linesize + c`.
//! * C `uint8_t *const *ref_picture` becomes `&[&[u8]; 3]`, each slice
//!   starting at the visible `(0, 0)` of the corresponding reference plane.
//! * C `s->sc.edge_emu_buffer` / `s->sc.obmc_scratchpad` are threaded through
//!   as separate `&mut [u8]` parameters (the C code only uses them as scratch
//!   storage, so this is behaviour-preserving and keeps `s` immutable).
//! * C `ptrdiff_t linesize` stays `isize`. Negative strides are **not**
//!   supported (a Rust slice cannot address memory before its start); the
//!   port documents this and the offset conversions use `as usize`.
//! * C `s->cur_pic.ptr->f->data` (the self-reference used by field pictures)
//!   becomes a local `[&[u8]; 3]` borrowed from `s.cur_pic.data`.
//! * C `av_assert2` → `debug_assert!`, C `av_unreachable` → `unreachable!`,
//!   C `av_log(s->avctx, AV_LOG_DEBUG, ...)` → [`rustmpeg_util::log::av_log`]
//!   with a `None` log context (the only call is the MPEG-1/2 out-of-bounds
//!   debug message; the log context has no effect on decoded pixels).
//!
//! # Build configuration
//!
//! The C file is compiled with the default `FFmpeg` component set. The
//! `CONFIG_*` guards are modelled as `const bool` below (`CONFIG_SMALL` is
//! `false`, `CONFIG_GRAY`/`CONFIG_H261_*`/`CONFIG_MPEG4_DECODER`/
//! `CONFIG_WMV2_DECODER` are `true`). Change them only together with the
//! corresponding crate-level component configuration.
//!
//! # External hooks
//!
//! `ff_mpeg4_mcsel_motion` (MPEG-4 GMC/sprite, owned by `mpeg4videodec.c`)
//! and `ff_mspel_motion` (WMV2, owned by `wmv2dec.c`) are **not** part of
//! this file. They are modelled as optional function-pointer fields
//! [`MpegEncContext::mpeg4_mcsel_motion`] / [`MpegEncContext::mspel_motion`]
//! that the owning codec module must wire up. When unset, the corresponding
//! `MV_TYPE_16X16` sub-path is a no-op (documented limit; the C build always
//! links them).
//!
//! `ff_h261_loop_filter` is owned by [`crate::h261_common`] and called
//! directly, exactly like the C link.
//!
//! # Documented limits
//!
//! * **Aliasing.** In C the field-picture self-reference
//!   (`ref_picture = s->cur_pic.ptr->f->data`) makes the source and
//!   destination point at the same allocation. The Rust port passes the
//!   reference planes as `&[u8]` and the destination as `&mut [u8]`; the
//!   caller must guarantee the read and write *regions* are disjoint (they
//!   are: opposite fields / opposite 16x8 halves), even though the slices
//!   overlap. This matches the C semantics.
//! * **Buffer sizes.** `edge_emu_buffer` must be at least
//!   `FFALIGN(linesize + 64, 32) * 280` bytes and `obmc_scratchpad` at least
//!   `FFALIGN(linesize + 64, 32) * 128 - 16` bytes (the exact sizes
//!   `ff_mpv_framesize_alloc` allocates); [`ScratchpadContext::new`] builds
//!   them. Reference planes must be large enough for the half-pel kernels to
//!   read one extra row/column past the block (the emulated-edge condition
//!   guarantees the visible picture plus one row/column is addressed).
//! * **Prefetch.** C `prefetch` is a hint with no architectural effect; the
//!   C reference implementation is a no-op. Out-of-range prefetch offsets
//!   (which C would form as out-of-bounds pointers) are clamped to an empty
//!   slice here.
//! * **SIMD.** The architecture-specific `ff_hpeldsp_init_*` /
//!   `ff_qpeldsp_init_*` / `ff_videodsp_init_*` overrides are not ported
//!   (they belong to `rustmpeg-simd`); the C reference kernels installed by
//!   `HpelDSPContext::default()` / `QpelDSPContext::default()` /
//!   `VideoDSPContext::default()` are bit-exact with them.
//!
//! # Traps
//!
//! * `hpel_motion` clips `src_x`/`src_y` to `[-16, width]`/`[-16, height]`
//!   and only sets the half-pel bit when the clipped coordinate is *not*
//!   equal to `width`/`height` (the `av_clip` upper bound is inclusive).
//! * `mpeg_motion_internal` uses `s->cur_pic.linesize[0..1]` (which may
//!   differ from `s->linesize` for field pictures) for the pixel-op strides
//!   but `s->linesize`/`s->uvlinesize` for the edge-buffer layout.
//! * The chroma-MV derivation has three mutually exclusive branches:
//!   `FMT_H263` (with the `FF_BUG_HPEL_CHROMA` field special case), `FMT_H261`
//!   (full-pel chroma, `motion/4`), and `FMT_MPEG1` (420/422/444).
//! * `qpel_motion`'s `rtab` workaround indexes with `motion_x & 7` (the
//!   table has 8 entries) and the final `mx = (mx >> 1) | (mx & 1)` is
//!   applied *before* `uvdxy` is derived and before `mx >>= 1`.
//! * `chroma_4mv_motion` rounds the *sum* of the four 8x8 MVs with
//!   `ff_h263_round_chroma` and clears the half-pel bits when the clipped
//!   coordinate equals `width>>1`/`height>>1`.
//! * `apply_obmc` copies 4 bytes (`AV_COPY32`) per motion-val entry and uses
//!   `IS_INTRA(a) == ((a) & 7)`, not `MB_TYPE_INTRA`.
//! * `put_obmc`'s weights sum to 8 (not 16); the rounding constant is 4 and
//!   the shift is 3.
//! * `MV_TYPE_DMV` swaps `pix_op` to `s->hdsp.avg_pixels_tab` after the first
//!   put, and the frame case loops `i` (field pair) outer / `j` (field)
//!   inner with `field_select = j ^ i`.
//! * `prefetch_motion`'s chroma prefetch uses the *plane distance*
//!   `pix[2] - pix[1]` as the stride, not `uvlinesize`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_late_init
)]

use rustmpeg_codec_core::avcodec::{
    AV_CODEC_FLAG_GRAY, FF_BUG_HPEL_CHROMA, FF_BUG_IEDGE, FF_BUG_QPEL_CHROMA, FF_BUG_QPEL_CHROMA2,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_WMV2,
};
use rustmpeg_codec_core::hpeldsp::{HpelDSPContext, OpPixelsFunc};
use rustmpeg_codec_core::qpeldsp::{QpelDSPContext, QpelMcFunc};
use rustmpeg_codec_core::videodsp::VideoDSPContext;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::log::{AV_LOG_DEBUG, av_log};

// ---------------------------------------------------------------------------
// Build configuration (default FFmpeg component set)
// ---------------------------------------------------------------------------

/// `CONFIG_SMALL` (`config_components.h`).
const CONFIG_SMALL: bool = false;
/// `CONFIG_GRAY`.
const CONFIG_GRAY: bool = true;
/// `CONFIG_H261_ENCODER`.
const CONFIG_H261_ENCODER: bool = true;
/// `CONFIG_H261_DECODER`.
const CONFIG_H261_DECODER: bool = true;
/// `CONFIG_MPEG4_DECODER`.
const CONFIG_MPEG4_DECODER: bool = true;
/// `CONFIG_WMV2_DECODER`.
const CONFIG_WMV2_DECODER: bool = true;

// ---------------------------------------------------------------------------
// enums / constants (mpegvideo.h, mpegutils.h)
// ---------------------------------------------------------------------------

/// `enum OutputFormat` (`mpegvideo.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum OutputFormat {
    /// `FMT_MPEG1 = 0`.
    #[default]
    Mpeg1 = 0,
    /// `FMT_H261 = 1`.
    H261 = 1,
    /// `FMT_H263 = 2`.
    H263 = 2,
    /// `FMT_MJPEG = 3`.
    Mjpeg = 3,
    /// `FMT_SPEEDHQ = 4`.
    Speedhq = 4,
}

/// `PICT_TOP_FIELD` (`mpegutils.h`).
pub const PICT_TOP_FIELD: i32 = 1;
/// `PICT_BOTTOM_FIELD` (`mpegutils.h`).
pub const PICT_BOTTOM_FIELD: i32 = 2;
/// `PICT_FRAME` (`mpegutils.h`).
pub const PICT_FRAME: i32 = 3;

/// `IS_INTRA(a) == ((a) & 7)` (`mpegutils.h`).
pub const IS_INTRA_MASK: u32 = 7;

/// `MV_TYPE_16X16` (`mpegvideo.h`).
pub const MV_TYPE_16X16: i32 = 0;
/// `MV_TYPE_8X8`.
pub const MV_TYPE_8X8: i32 = 1;
/// `MV_TYPE_16X8`.
pub const MV_TYPE_16X8: i32 = 2;
/// `MV_TYPE_FIELD`.
pub const MV_TYPE_FIELD: i32 = 3;
/// `MV_TYPE_DMV`.
pub const MV_TYPE_DMV: i32 = 4;

/// `MV_DIR_FORWARD` (`mpegvideo.h`).
pub const MV_DIR_FORWARD: i32 = 1;
/// `MV_DIR_BACKWARD`.
pub const MV_DIR_BACKWARD: i32 = 2;

// ---------------------------------------------------------------------------
// external hooks (owned by other codec modules)
// ---------------------------------------------------------------------------

/// `ff_mpeg4_mcsel_motion` (`mpeg4videodec.h`): MPEG-4 GMC/sprite MC.
pub type Mpeg4McselMotionFn =
    fn(&MpegEncContext, &mut [u8], &mut [u8], &mut [u8], &[&[u8]; 3]);

/// `ff_mspel_motion` (`wmv2dec.h`): WMV2 ms-pel MC.
pub type MspelMotionFn = fn(
    &MpegEncContext,
    &mut [u8],
    &mut [u8],
    &mut [u8],
    &[&[u8]; 3],
    &[[OpPixelsFunc; 4]; 4],
    i32,
    i32,
    i32,
);

// ---------------------------------------------------------------------------
// structs (mpegpicture.h, mpegvideo.h)
// ---------------------------------------------------------------------------

/// `ScratchpadContext` (`mpegpicture.h`) — the two scratch buffers used by
/// this file. `linesize` is the luma stride they were allocated for.
#[derive(Clone, Default)]
pub struct ScratchpadContext {
    /// `edge_emu_buffer`: edge-emulation destination.
    pub edge_emu_buffer: Vec<u8>,
    /// `obmc_scratchpad`: OBMC intermediate blocks.
    pub obmc_scratchpad: Vec<u8>,
    /// `linesize` the buffers were allocated for.
    pub linesize: i32,
}

impl ScratchpadContext {
    /// Allocate the scratch buffers exactly like `ff_mpv_framesize_alloc`
    /// (`mpegpicture.c`): `alloc_size = FFALIGN(|linesize| + 64, 32)`,
    /// `edge_emu_buffer = alloc_size * 280` bytes,
    /// `obmc_scratchpad = alloc_size * 128 - 16` bytes.
    ///
    /// # Panics
    ///
    /// Panics on allocation failure (OOM).
    #[must_use]
    pub fn new(linesize: i32) -> Self {
        let linesizeabs = linesize.unsigned_abs();
        let alloc_size = (linesizeabs + 64 + 31) & !31;
        let emu_edge_height: u32 = 4 * 70;
        let edge_emu_buffer = vec![0u8; alloc_size as usize * emu_edge_height as usize];
        let obmc_scratchpad = vec![0u8; alloc_size as usize * 4 * 16 * 2 - 16];
        Self {
            edge_emu_buffer,
            obmc_scratchpad,
            linesize,
        }
    }
}

/// `MPVWorkPicture` (`mpegpicture.h`) — the subset used by
/// `mpegvideo_motion.c`.
#[derive(Clone, Default)]
pub struct MpvWorkPicture {
    /// `uint8_t *data[MPV_MAX_PLANES]` — visible `(0, 0)` plane origins.
    pub data: [Vec<u8>; 3],
    /// `ptrdiff_t linesize[MPV_MAX_PLANES]`.
    pub linesize: [isize; 3],
    /// `int16_t (*motion_val[2])[2]`.
    pub motion_val: [Vec<[i16; 2]>; 2],
    /// `uint32_t *mb_type`.
    pub mb_type: Vec<u32>,
    /// `int reference`.
    pub reference: i32,
}

/// `MpegEncContext` (`mpegvideo.h`) — the subset read by
/// `mpegvideo_motion.c`. All fields keep their C types (`int` → `i32`,
/// `ptrdiff_t` → `isize`, `uint32_t` → `u32`).
#[derive(Clone, Default)]
pub struct MpegEncContext {
    /// `s->avctx->flags` (only `AV_CODEC_FLAG_GRAY` is consulted).
    pub avctx_flags: i64,
    /// `av_codec_is_decoder(s->avctx->codec)` (debug assert only).
    pub avctx_is_decoder: bool,
    /// `width` — picture width (multiple of 16).
    pub width: i32,
    /// `height` — picture height (multiple of 16).
    pub height: i32,
    /// `out_format`.
    pub out_format: OutputFormat,
    /// `codec_id`.
    pub codec_id: i32,
    /// `workaround_bugs` (C `int`, but the `FF_BUG_*` flags are `i64`).
    pub workaround_bugs: i64,
    /// `mb_width`.
    pub mb_width: i32,
    /// `mb_height`.
    pub mb_height: i32,
    /// `mb_stride` (`mb_width + 1`).
    pub mb_stride: i32,
    /// `b8_stride` (`2 * mb_width + 1`).
    pub b8_stride: i32,
    /// `h_edge_pos`.
    pub h_edge_pos: i32,
    /// `v_edge_pos`.
    pub v_edge_pos: i32,
    /// `linesize` (luma, bytes).
    pub linesize: isize,
    /// `uvlinesize` (chroma, bytes).
    pub uvlinesize: isize,
    /// `last_pic`.
    pub last_pic: MpvWorkPicture,
    /// `next_pic`.
    pub next_pic: MpvWorkPicture,
    /// `cur_pic`.
    pub cur_pic: MpvWorkPicture,
    /// `mb_skipped`.
    pub mb_skipped: i32,
    /// `sc` — scratch buffers (read-only here; the buffers are threaded
    /// through the functions as `&mut [u8]`).
    pub sc: ScratchpadContext,
    /// `hdsp` (only `avg_pixels_tab` is read, by `MV_TYPE_DMV`).
    pub hdsp: HpelDSPContext,
    /// `qdsp` (kept for completeness; `qpix_op` is passed in).
    pub qdsp: QpelDSPContext,
    /// `vdsp` (`emulated_edge_mc`, `prefetch`).
    pub vdsp: VideoDSPContext,
    /// `mv_dir`.
    pub mv_dir: i32,
    /// `mv_type`.
    pub mv_type: i32,
    /// `mv[2][4][2]`.
    pub mv: [[[i32; 2]; 4]; 2],
    /// `field_select[2][2]`.
    pub field_select: [[i32; 2]; 2],
    /// `no_rounding`.
    pub no_rounding: i32,
    /// `mb_x`.
    pub mb_x: i32,
    /// `mb_y`.
    pub mb_y: i32,
    /// `obmc`.
    pub obmc: i32,
    /// `mcsel`.
    pub mcsel: i32,
    /// `quarter_sample`.
    pub quarter_sample: i32,
    /// `mspel`.
    pub mspel: i32,
    /// `picture_structure`.
    pub picture_structure: i32,
    /// `chroma_x_shift`.
    pub chroma_x_shift: i32,
    /// `chroma_y_shift`.
    pub chroma_y_shift: i32,
    /// `first_field`.
    pub first_field: i32,
    /// `mtype` (H.261 loop-filter flag).
    pub mtype: i32,
    /// `pict_type`.
    pub pict_type: i32,
    /// `ff_mpeg4_mcsel_motion` hook (see module docs).
    pub mpeg4_mcsel_motion: Option<Mpeg4McselMotionFn>,
    /// `ff_mspel_motion` hook (see module docs).
    pub mspel_motion: Option<MspelMotionFn>,
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

/// `av_clip(int a, int amin, int amax)` (`libavutil/common.h`).
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `FFMAX(a, b)` (`libavutil/common.h`).
#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `!CONFIG_GRAY || !(s->avctx->flags & AV_CODEC_FLAG_GRAY)`.
#[inline]
fn skip_chroma(s: &MpegEncContext) -> bool {
    !CONFIG_GRAY || (s.avctx_flags & AV_CODEC_FLAG_GRAY) != 0
}

/// `ff_h263_round_chroma(x)` (`h263.h`).
#[inline]
#[must_use]
pub fn ff_h263_round_chroma(x: i32) -> i32 {
    //FIXME static or not?
    const H263_CHROMA_ROUNDTAB: [i32; 16] = [
        //  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
        0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1,
    ];
    H263_CHROMA_ROUNDTAB[(x & 0xf) as usize] + (x >> 3)
}

// ---------------------------------------------------------------------------
// hpel_motion
// ---------------------------------------------------------------------------

/// `static inline int hpel_motion(MpegEncContext *s, uint8_t *dest,
/// uint8_t *src, int src_x, int src_y, const op_pixels_func *pix_op,
/// int motion_x, int motion_y)`.
///
/// Returns the C `emu` flag (1 when the edge-emulation buffer was used).
#[allow(clippy::too_many_arguments)]
pub fn hpel_motion(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest: &mut [u8],
    src: &[u8],
    src_x: i32,
    src_y: i32,
    pix_op: &[OpPixelsFunc; 4],
    motion_x: i32,
    motion_y: i32,
) -> i32 {
    let mut dxy = 0;
    let mut emu = 0;

    let mut src_x = src_x + (motion_x >> 1);
    let mut src_y = src_y + (motion_y >> 1);

    /* WARNING: do no forget half pels */
    src_x = av_clip(src_x, -16, s.width); // FIXME unneeded for emu?
    if src_x != s.width {
        dxy |= motion_x & 1;
    }
    src_y = av_clip(src_y, -16, s.height);
    if src_y != s.height {
        dxy |= (motion_y & 1) << 1;
    }

    if (src_x as u32) >= ffmax(s.h_edge_pos - (motion_x & 1) - 7, 0) as u32
        || (src_y as u32) >= ffmax(s.v_edge_pos - (motion_y & 1) - 7, 0) as u32
    {
        (s.vdsp.emulated_edge_mc)(
            edge_emu_buffer,
            src,
            s.linesize,
            s.linesize,
            9,
            9,
            src_x,
            src_y,
            s.h_edge_pos,
            s.v_edge_pos,
        );
        pix_op[dxy as usize](dest, edge_emu_buffer, s.linesize, 8);
        emu = 1;
    } else {
        let off = src_y as isize * s.linesize + src_x as isize;
        debug_assert!(off >= 0);
        pix_op[dxy as usize](dest, &src[off as usize..], s.linesize, 8);
    }
    emu
}

// ---------------------------------------------------------------------------
// mpeg_motion_internal
// ---------------------------------------------------------------------------

/// `static av_always_inline void mpeg_motion_internal(...)`.
#[allow(clippy::too_many_arguments)]
pub fn mpeg_motion_internal(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    field_based: i32,
    bottom_field: i32,
    field_select: i32,
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    h: i32,
    is_mpeg12: bool,
    is_16x8: i32,
    mb_y: i32,
) {
    let v_edge_pos = s.v_edge_pos >> field_based;
    let linesize = s.cur_pic.linesize[0] << field_based;
    let uvlinesize = s.cur_pic.linesize[1] << field_based;
    let block_y_half = field_based | is_16x8;

    let dxy = ((motion_y & 1) << 1) | (motion_x & 1);
    let src_x = s.mb_x * 16 + (motion_x >> 1);
    let src_y = (mb_y << (4 - block_y_half)) + (motion_y >> 1);

    let (uvdxy, uvsrc_x, uvsrc_y);
    if !is_mpeg12 && s.out_format == OutputFormat::H263 {
        if (s.workaround_bugs & FF_BUG_HPEL_CHROMA) != 0 && field_based != 0 {
            let mx = (motion_x >> 1) | (motion_x & 1);
            let my = motion_y >> 1;
            uvdxy = ((my & 1) << 1) | (mx & 1);
            uvsrc_x = s.mb_x * 8 + (mx >> 1);
            uvsrc_y = (mb_y << (3 - block_y_half)) + (my >> 1);
        } else {
            uvdxy = dxy | (motion_y & 2) | ((motion_x & 2) >> 1);
            uvsrc_x = src_x >> 1;
            uvsrc_y = src_y >> 1;
        }
    // Even chroma mv's are full pel in H261
    } else if !CONFIG_SMALL && !is_mpeg12 || CONFIG_SMALL && s.out_format == OutputFormat::H261 {
        debug_assert_eq!(s.out_format, OutputFormat::H261);
        let mx = motion_x / 4;
        let my = motion_y / 4;
        uvdxy = 0;
        uvsrc_x = s.mb_x * 8 + mx;
        uvsrc_y = mb_y * 8 + my;
    } else {
        debug_assert_eq!(s.out_format, OutputFormat::Mpeg1);
        if s.chroma_y_shift != 0 {
            let mx = motion_x / 2;
            let my = motion_y / 2;
            uvdxy = ((my & 1) << 1) | (mx & 1);
            uvsrc_x = s.mb_x * 8 + (mx >> 1);
            uvsrc_y = (mb_y << (3 - block_y_half)) + (my >> 1);
        } else if s.chroma_x_shift != 0 {
            // Chroma422
            let mx = motion_x / 2;
            uvdxy = ((motion_y & 1) << 1) | (mx & 1);
            uvsrc_x = s.mb_x * 8 + (mx >> 1);
            uvsrc_y = src_y;
        } else {
            // Chroma444
            uvdxy = dxy;
            uvsrc_x = src_x;
            uvsrc_y = src_y;
        }
    }

    let y_off = src_y as isize * linesize + src_x as isize;
    let uv_off = uvsrc_y as isize * uvlinesize + uvsrc_x as isize;

    let emu = (src_x as u32) >= ffmax(s.h_edge_pos - (motion_x & 1) - 15, 0) as u32
        || (src_y as u32) >= ffmax(v_edge_pos - (motion_y & 1) - h + 1, 0) as u32;

    let ptr_y: &[u8];
    let ptr_cb: &[u8];
    let ptr_cr: &[u8];
    if emu {
        if is_mpeg12
            || (CONFIG_SMALL
                && (s.codec_id == AV_CODEC_ID_MPEG2VIDEO
                    || s.codec_id == AV_CODEC_ID_MPEG1VIDEO))
        {
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!("MPEG motion vector out of boundary ({src_x} {src_y})\n"),
            );
            return;
        }
        let src_y_emu = ((src_y as u32) << field_based) as i32;
        let chroma = !skip_chroma(s);
        let ubuf_off = 18 * s.linesize as usize;
        let mut vbuf_off = ubuf_off + 10 * s.uvlinesize as usize;
        if (s.workaround_bugs & FF_BUG_IEDGE) != 0 {
            vbuf_off -= s.uvlinesize as usize;
        }
        let uvsrc_y_emu = ((uvsrc_y as u32) << field_based) as i32;
        // All mutable edge-buffer writes happen before the immutable
        // source slices below are taken (the C code overlaps ubuf/vbuf
        // when FF_BUG_IEDGE is set, so the two calls must stay sequential).
        (s.vdsp.emulated_edge_mc)(
            edge_emu_buffer,
            ref_picture[0],
            s.linesize,
            s.linesize,
            17,
            17 + field_based,
            src_x,
            src_y_emu,
            s.h_edge_pos,
            s.v_edge_pos,
        );
        if chroma {
            (s.vdsp.emulated_edge_mc)(
                &mut edge_emu_buffer[ubuf_off..],
                ref_picture[1],
                s.uvlinesize,
                s.uvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y_emu,
                s.h_edge_pos >> 1,
                s.v_edge_pos >> 1,
            );
            (s.vdsp.emulated_edge_mc)(
                &mut edge_emu_buffer[vbuf_off..],
                ref_picture[2],
                s.uvlinesize,
                s.uvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y_emu,
                s.h_edge_pos >> 1,
                s.v_edge_pos >> 1,
            );
        }
        ptr_y = &*edge_emu_buffer;
        if chroma {
            ptr_cb = &edge_emu_buffer[ubuf_off..];
            ptr_cr = &edge_emu_buffer[vbuf_off..];
        } else {
            ptr_cb = &[];
            ptr_cr = &[];
        }
    } else {
        debug_assert!(y_off >= 0 && uv_off >= 0);
        ptr_y = &ref_picture[0][y_off as usize..];
        ptr_cb = &ref_picture[1][uv_off as usize..];
        ptr_cr = &ref_picture[2][uv_off as usize..];
    }

    /* FIXME use this for field pix too instead of the obnoxious hack which
     * changes picture.data */
    let (dy_off, dcb_off, dcr_off) = if bottom_field != 0 {
        (
            s.linesize as usize,
            s.uvlinesize as usize,
            s.uvlinesize as usize,
        )
    } else {
        (0, 0, 0)
    };

    let field_off_y = if field_select != 0 {
        s.linesize as usize
    } else {
        0
    };
    let field_off_uv = if field_select != 0 {
        s.uvlinesize as usize
    } else {
        0
    };

    pix_op[0][dxy as usize](
        &mut dest_y[dy_off..],
        &ptr_y[field_off_y..],
        linesize,
        h,
    );

    if !skip_chroma(s) {
        pix_op[s.chroma_x_shift as usize][uvdxy as usize](
            &mut dest_cb[dcb_off..],
            &ptr_cb[field_off_uv..],
            uvlinesize,
            h >> s.chroma_y_shift,
        );
        pix_op[s.chroma_x_shift as usize][uvdxy as usize](
            &mut dest_cr[dcr_off..],
            &ptr_cr[field_off_uv..],
            uvlinesize,
            h >> s.chroma_y_shift,
        );
    }
    if !is_mpeg12
        && (CONFIG_H261_ENCODER || CONFIG_H261_DECODER)
        && s.out_format == OutputFormat::H261
    {
        crate::h261_common::ff_h261_loop_filter(
            dest_y,
            dest_cb,
            dest_cr,
            s.linesize as usize,
            s.uvlinesize as usize,
            s.mtype,
        );
    }
}

/// `static void mpeg_motion(...)` — apply one MPEG motion vector to the
/// three components.
#[allow(clippy::too_many_arguments)]
pub fn mpeg_motion(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    field_select: i32,
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    h: i32,
    is_16x8: i32,
    mb_y: i32,
) {
    if !CONFIG_SMALL && s.out_format == OutputFormat::Mpeg1 {
        mpeg_motion_internal(
            s,
            edge_emu_buffer,
            dest_y,
            dest_cb,
            dest_cr,
            0,
            0,
            field_select,
            ref_picture,
            pix_op,
            motion_x,
            motion_y,
            h,
            true,
            is_16x8,
            mb_y,
        );
    } else {
        mpeg_motion_internal(
            s,
            edge_emu_buffer,
            dest_y,
            dest_cb,
            dest_cr,
            0,
            0,
            field_select,
            ref_picture,
            pix_op,
            motion_x,
            motion_y,
            h,
            false,
            is_16x8,
            mb_y,
        );
    }
}

/// `static void mpeg_motion_field(...)`.
#[allow(clippy::too_many_arguments)]
pub fn mpeg_motion_field(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    bottom_field: i32,
    field_select: i32,
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    motion_x: i32,
    motion_y: i32,
    mb_y: i32,
) {
    if !CONFIG_SMALL && s.out_format == OutputFormat::Mpeg1 {
        mpeg_motion_internal(
            s,
            edge_emu_buffer,
            dest_y,
            dest_cb,
            dest_cr,
            1,
            bottom_field,
            field_select,
            ref_picture,
            pix_op,
            motion_x,
            motion_y,
            8,
            true,
            0,
            mb_y,
        );
    } else {
        mpeg_motion_internal(
            s,
            edge_emu_buffer,
            dest_y,
            dest_cb,
            dest_cr,
            1,
            bottom_field,
            field_select,
            ref_picture,
            pix_op,
            motion_x,
            motion_y,
            8,
            false,
            0,
            mb_y,
        );
    }
}

// ---------------------------------------------------------------------------
// put_obmc / obmc_motion
// ---------------------------------------------------------------------------

/// `static inline void put_obmc(uint8_t *dst, uint8_t *const src[5],
/// int stride)`.
pub fn put_obmc(dst: &mut [u8], src: &[&[u8]; 5], stride: isize) {
    let top = src[1];
    let left = src[2];
    let mid = src[0];
    let right = src[3];
    let bottom = src[4];

    macro_rules! obmc_filter {
        ($x:expr, $t:expr, $l:expr, $m:expr, $r:expr, $b:expr) => {
            dst[$x] = ((i32::from($t) * i32::from(top[$x])
                + i32::from($l) * i32::from(left[$x])
                + i32::from($m) * i32::from(mid[$x])
                + i32::from($r) * i32::from(right[$x])
                + i32::from($b) * i32::from(bottom[$x])
                + 4)
                >> 3) as u8;
        };
    }
    macro_rules! obmc_filter4 {
        ($x:expr, $st:expr, $t:expr, $l:expr, $m:expr, $r:expr, $b:expr) => {
            obmc_filter!($x, $t, $l, $m, $r, $b);
            obmc_filter!($x + 1, $t, $l, $m, $r, $b);
            obmc_filter!($x + $st, $t, $l, $m, $r, $b);
            obmc_filter!($x + 1 + $st, $t, $l, $m, $r, $b);
        };
    }

    let stride = stride as usize;
    let mut x = 0usize;
    obmc_filter!(x, 2, 2, 4, 0, 0);
    obmc_filter!(x + 1, 2, 1, 5, 0, 0);
    obmc_filter4!(x + 2, stride, 2, 1, 5, 0, 0);
    obmc_filter4!(x + 4, stride, 2, 0, 5, 1, 0);
    obmc_filter!(x + 6, 2, 0, 5, 1, 0);
    obmc_filter!(x + 7, 2, 0, 4, 2, 0);
    x += stride;
    obmc_filter!(x, 1, 2, 5, 0, 0);
    obmc_filter!(x + 1, 1, 2, 5, 0, 0);
    obmc_filter!(x + 6, 1, 0, 5, 2, 0);
    obmc_filter!(x + 7, 1, 0, 5, 2, 0);
    x += stride;
    obmc_filter4!(x, stride, 1, 2, 5, 0, 0);
    obmc_filter4!(x + 2, stride, 1, 1, 6, 0, 0);
    obmc_filter4!(x + 4, stride, 1, 0, 6, 1, 0);
    obmc_filter4!(x + 6, stride, 1, 0, 5, 2, 0);
    x += 2 * stride;
    obmc_filter4!(x, stride, 0, 2, 5, 0, 1);
    obmc_filter4!(x + 2, stride, 0, 1, 6, 0, 1);
    obmc_filter4!(x + 4, stride, 0, 0, 6, 1, 1);
    obmc_filter4!(x + 6, stride, 0, 0, 5, 2, 1);
    x += 2 * stride;
    obmc_filter!(x, 0, 2, 5, 0, 1);
    obmc_filter!(x + 1, 0, 2, 5, 0, 1);
    obmc_filter4!(x + 2, stride, 0, 1, 5, 0, 2);
    obmc_filter4!(x + 4, stride, 0, 0, 5, 1, 2);
    obmc_filter!(x + 6, 0, 0, 5, 2, 1);
    obmc_filter!(x + 7, 0, 0, 5, 2, 1);
    x += stride;
    obmc_filter!(x, 0, 2, 4, 0, 2);
    obmc_filter!(x + 1, 0, 1, 5, 0, 2);
    obmc_filter!(x + 6, 0, 0, 5, 1, 2);
    obmc_filter!(x + 7, 0, 0, 4, 2, 2);
}

/// `static inline void obmc_motion(...)` — OBMC for one 8x8 luma block.
#[allow(clippy::too_many_arguments)]
pub fn obmc_motion(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    obmc_scratchpad: &mut [u8],
    dest: &mut [u8],
    src: &[u8],
    src_x: i32,
    src_y: i32,
    pix_op: &[OpPixelsFunc; 4],
    mv: &[[i16; 2]; 5], // mid top left right bottom
) {
    const MID: usize = 0;
    debug_assert_eq!(s.quarter_sample, 0);

    let mut offs = [0usize; 5];
    for i in 0..5 {
        if i > 0 && mv[i] == mv[MID] {
            offs[i] = offs[MID];
        } else {
            offs[i] = 8 * (i & 1) + s.linesize as usize * 8 * (i >> 1);
            hpel_motion(
                s,
                edge_emu_buffer,
                &mut obmc_scratchpad[offs[i]..],
                src,
                src_x,
                src_y,
                pix_op,
                i32::from(mv[i][0]),
                i32::from(mv[i][1]),
            );
        }
    }

    let ptr: [&[u8]; 5] = [
        &obmc_scratchpad[offs[0]..],
        &obmc_scratchpad[offs[1]..],
        &obmc_scratchpad[offs[2]..],
        &obmc_scratchpad[offs[3]..],
        &obmc_scratchpad[offs[4]..],
    ];
    put_obmc(dest, &ptr, s.linesize);
}

// ---------------------------------------------------------------------------
// qpel_motion
// ---------------------------------------------------------------------------

/// `static inline void qpel_motion(...)`.
#[allow(clippy::too_many_arguments)]
pub fn qpel_motion(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    field_based: i32,
    bottom_field: i32,
    field_select: i32,
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    qpix_op: &[[QpelMcFunc; 16]; 2],
    motion_x: i32,
    motion_y: i32,
    h: i32,
) {
    let dxy = ((motion_y & 3) << 2) | (motion_x & 3);

    let src_x = s.mb_x * 16 + (motion_x >> 2);
    let src_y = s.mb_y * (16 >> field_based) + (motion_y >> 2);

    let v_edge_pos = s.v_edge_pos >> field_based;
    let linesize = s.linesize << field_based;
    let uvlinesize = s.uvlinesize << field_based;

    let mut mx;
    let mut my;
    if field_based != 0 {
        mx = motion_x / 2;
        my = motion_y >> 1;
    } else if (s.workaround_bugs & FF_BUG_QPEL_CHROMA2) != 0 {
        const RTAB: [i32; 8] = [0, 0, 1, 1, 0, 0, 0, 1];
        mx = (motion_x >> 1) + RTAB[(motion_x & 7) as usize];
        my = (motion_y >> 1) + RTAB[(motion_y & 7) as usize];
    } else if (s.workaround_bugs & FF_BUG_QPEL_CHROMA) != 0 {
        mx = (motion_x >> 1) | (motion_x & 1);
        my = (motion_y >> 1) | (motion_y & 1);
    } else {
        mx = motion_x / 2;
        my = motion_y / 2;
    }
    mx = (mx >> 1) | (mx & 1);
    my = (my >> 1) | (my & 1);

    let uvdxy = (mx & 1) | ((my & 1) << 1);
    mx >>= 1;
    my >>= 1;

    let uvsrc_x = s.mb_x * 8 + mx;
    let uvsrc_y = s.mb_y * (8 >> field_based) + my;

    let y_off = src_y as isize * linesize + src_x as isize;
    let uv_off = uvsrc_y as isize * uvlinesize + uvsrc_x as isize;

    let emu = (src_x as u32) >= ffmax(s.h_edge_pos - (motion_x & 3) - 15, 0) as u32
        || (src_y as u32) >= ffmax(v_edge_pos - (motion_y & 3) - h + 1, 0) as u32;

    let ptr_y: &[u8];
    let ptr_cb: &[u8];
    let ptr_cr: &[u8];
    if emu {
        let chroma = !skip_chroma(s);
        let ubuf_off = 18 * s.linesize as usize;
        let mut vbuf_off = ubuf_off + 10 * s.uvlinesize as usize;
        if (s.workaround_bugs & FF_BUG_IEDGE) != 0 {
            vbuf_off -= s.uvlinesize as usize;
        }
        // All mutable edge-buffer writes happen before the immutable
        // source slices below are taken.
        (s.vdsp.emulated_edge_mc)(
            edge_emu_buffer,
            ref_picture[0],
            s.linesize,
            s.linesize,
            17,
            17 + field_based,
            src_x,
            src_y * (1 << field_based),
            s.h_edge_pos,
            s.v_edge_pos,
        );
        if chroma {
            (s.vdsp.emulated_edge_mc)(
                &mut edge_emu_buffer[ubuf_off..],
                ref_picture[1],
                s.uvlinesize,
                s.uvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y * (1 << field_based),
                s.h_edge_pos >> 1,
                s.v_edge_pos >> 1,
            );
            (s.vdsp.emulated_edge_mc)(
                &mut edge_emu_buffer[vbuf_off..],
                ref_picture[2],
                s.uvlinesize,
                s.uvlinesize,
                9,
                9 + field_based,
                uvsrc_x,
                uvsrc_y * (1 << field_based),
                s.h_edge_pos >> 1,
                s.v_edge_pos >> 1,
            );
        }
        ptr_y = &*edge_emu_buffer;
        if chroma {
            ptr_cb = &edge_emu_buffer[ubuf_off..];
            ptr_cr = &edge_emu_buffer[vbuf_off..];
        } else {
            ptr_cb = &[];
            ptr_cr = &[];
        }
    } else {
        debug_assert!(y_off >= 0 && uv_off >= 0);
        ptr_y = &ref_picture[0][y_off as usize..];
        ptr_cb = &ref_picture[1][uv_off as usize..];
        ptr_cr = &ref_picture[2][uv_off as usize..];
    }

    let (dy_off, dcb_off, dcr_off) = if bottom_field != 0 {
        (
            s.linesize as usize,
            s.uvlinesize as usize,
            s.uvlinesize as usize,
        )
    } else {
        (0, 0, 0)
    };
    let field_off_y = if field_select != 0 {
        s.linesize as usize
    } else {
        0
    };
    let field_off_uv = if field_select != 0 {
        s.uvlinesize as usize
    } else {
        0
    };

    if field_based == 0 {
        qpix_op[0][dxy as usize](&mut dest_y[dy_off..], &ptr_y[field_off_y..], linesize);
    } else {
        // damn interlaced mode
        // FIXME boundary mirroring is not exactly correct here
        qpix_op[1][dxy as usize](
            &mut dest_y[dy_off..],
            &ptr_y[field_off_y..],
            linesize,
        );
        qpix_op[1][dxy as usize](
            &mut dest_y[dy_off + 8..],
            &ptr_y[field_off_y + 8..],
            linesize,
        );
    }
    if !skip_chroma(s) {
        pix_op[1][uvdxy as usize](
            &mut dest_cr[dcr_off..],
            &ptr_cr[field_off_uv..],
            uvlinesize,
            h >> 1,
        );
        pix_op[1][uvdxy as usize](
            &mut dest_cb[dcb_off..],
            &ptr_cb[field_off_uv..],
            uvlinesize,
            h >> 1,
        );
    }
}

// ---------------------------------------------------------------------------
// chroma_4mv_motion
// ---------------------------------------------------------------------------

/// `static void chroma_4mv_motion(...)` — H.263 chroma 4MV MC.
#[allow(clippy::too_many_arguments)]
pub fn chroma_4mv_motion(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    ref_picture: &[&[u8]; 3],
    pix_op: &[OpPixelsFunc; 4],
    mx: i32,
    my: i32,
) {
    let mut mx = ff_h263_round_chroma(mx);
    let mut my = ff_h263_round_chroma(my);

    let mut dxy = ((my & 1) << 1) | (mx & 1);
    mx >>= 1;
    my >>= 1;

    let mut src_x = s.mb_x * 8 + mx;
    let mut src_y = s.mb_y * 8 + my;
    src_x = av_clip(src_x, -8, s.width >> 1);
    if src_x == (s.width >> 1) {
        dxy &= !1;
    }
    src_y = av_clip(src_y, -8, s.height >> 1);
    if src_y == (s.height >> 1) {
        dxy &= !2;
    }

    let off = src_y as isize * s.uvlinesize + src_x as isize;
    let mut emu = 0;
    if (src_x as u32) >= ffmax((s.h_edge_pos >> 1) - (dxy & 1) - 7, 0) as u32
        || (src_y as u32) >= ffmax((s.v_edge_pos >> 1) - (dxy >> 1) - 7, 0) as u32
    {
        (s.vdsp.emulated_edge_mc)(
            edge_emu_buffer,
            ref_picture[1],
            s.uvlinesize,
            s.uvlinesize,
            9,
            9,
            src_x,
            src_y,
            s.h_edge_pos >> 1,
            s.v_edge_pos >> 1,
        );
        pix_op[dxy as usize](dest_cb, edge_emu_buffer, s.uvlinesize, 8);
        emu = 1;
    } else {
        debug_assert!(off >= 0);
        pix_op[dxy as usize](dest_cb, &ref_picture[1][off as usize..], s.uvlinesize, 8);
    }

    if emu != 0 {
        (s.vdsp.emulated_edge_mc)(
            edge_emu_buffer,
            ref_picture[2],
            s.uvlinesize,
            s.uvlinesize,
            9,
            9,
            src_x,
            src_y,
            s.h_edge_pos >> 1,
            s.v_edge_pos >> 1,
        );
        pix_op[dxy as usize](dest_cr, edge_emu_buffer, s.uvlinesize, 8);
    } else {
        pix_op[dxy as usize](dest_cr, &ref_picture[2][off as usize..], s.uvlinesize, 8);
    }
}

// ---------------------------------------------------------------------------
// prefetch_motion
// ---------------------------------------------------------------------------

/// `static inline void prefetch_motion(...)`.
pub fn prefetch_motion(s: &MpegEncContext, pix: &[&[u8]; 3], dir: i32) {
    /* fetch pixels for estimated mv 4 macroblocks ahead
     * optimized for 64byte cache lines */
    let shift = if s.quarter_sample != 0 { 2 } else { 1 };
    let mx = (s.mv[dir as usize][0][0] >> shift) + 16 * s.mb_x + 8;
    let my = (s.mv[dir as usize][0][1] >> shift) + 16 * s.mb_y;
    let off = mx + (my + (s.mb_x & 3) * 4) * s.linesize as i32 + 64;

    // C forms `pix[0] + off` which may be out of bounds; prefetch is a hint
    // with no architectural effect, so clamp to an empty slice.
    let p = pix[0].get(off as usize..).unwrap_or(&[]);
    (s.vdsp.prefetch)(p, s.linesize, 4);
    let off = (mx >> 1) + ((my >> 1) + (s.mb_x & 7)) * s.uvlinesize as i32 + 64;
    let p = pix[1].get(off as usize..).unwrap_or(&[]);
    let stride = pix[2].as_ptr() as isize - pix[1].as_ptr() as isize;
    (s.vdsp.prefetch)(p, stride, 2);
}

// ---------------------------------------------------------------------------
// apply_obmc
// ---------------------------------------------------------------------------

/// `static inline void apply_obmc(...)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_obmc(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    obmc_scratchpad: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
) {
    let mut mv_cache = [[[0i16; 2]; 4]; 4];
    let cur_frame = &s.cur_pic;
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let xy = mb_x + mb_y * s.mb_stride;
    let mot_stride = s.b8_stride;
    let mot_xy = mb_x * 2 + mb_y * 2 * mot_stride;

    debug_assert_eq!(s.mb_skipped, 0);

    mv_cache[1][1] = cur_frame.motion_val[0][mot_xy as usize];
    mv_cache[1][2] = cur_frame.motion_val[0][(mot_xy + 1) as usize];

    mv_cache[2][1] = cur_frame.motion_val[0][(mot_xy + mot_stride) as usize];
    mv_cache[2][2] = cur_frame.motion_val[0][(mot_xy + mot_stride + 1) as usize];

    mv_cache[3][1] = cur_frame.motion_val[0][(mot_xy + mot_stride) as usize];
    mv_cache[3][2] = cur_frame.motion_val[0][(mot_xy + mot_stride + 1) as usize];

    if mb_y == 0 || (cur_frame.mb_type[(xy - s.mb_stride) as usize] & IS_INTRA_MASK) != 0 {
        mv_cache[0][1] = mv_cache[1][1];
        mv_cache[0][2] = mv_cache[1][2];
    } else {
        mv_cache[0][1] = cur_frame.motion_val[0][(mot_xy - mot_stride) as usize];
        mv_cache[0][2] = cur_frame.motion_val[0][(mot_xy - mot_stride + 1) as usize];
    }

    if mb_x == 0 || (cur_frame.mb_type[(xy - 1) as usize] & IS_INTRA_MASK) != 0 {
        mv_cache[1][0] = mv_cache[1][1];
        mv_cache[2][0] = mv_cache[2][1];
    } else {
        mv_cache[1][0] = cur_frame.motion_val[0][(mot_xy - 1) as usize];
        mv_cache[2][0] = cur_frame.motion_val[0][(mot_xy - 1 + mot_stride) as usize];
    }

    if mb_x + 1 >= s.mb_width || (cur_frame.mb_type[(xy + 1) as usize] & IS_INTRA_MASK) != 0 {
        mv_cache[1][3] = mv_cache[1][2];
        mv_cache[2][3] = mv_cache[2][2];
    } else {
        mv_cache[1][3] = cur_frame.motion_val[0][(mot_xy + 2) as usize];
        mv_cache[2][3] = cur_frame.motion_val[0][(mot_xy + 2 + mot_stride) as usize];
    }

    let mut mx = 0i32;
    let mut my = 0i32;
    for i in 0..4 {
        let x = (i & 1) + 1;
        let y = (i >> 1) + 1;
        let mv: [[i16; 2]; 5] = [
            mv_cache[y][x],
            mv_cache[y - 1][x],
            mv_cache[y][x - 1],
            mv_cache[y][x + 1],
            mv_cache[y + 1][x],
        ];
        // FIXME cleanup
        let dest_off = (i & 1) * 8 + (i >> 1) * 8 * s.linesize as usize;
        obmc_motion(
            s,
            edge_emu_buffer,
            obmc_scratchpad,
            &mut dest_y[dest_off..],
            ref_picture[0],
            mb_x * 16 + (i as i32 & 1) * 8,
            mb_y * 16 + (i as i32 >> 1) * 8,
            &pix_op[1],
            &mv,
        );

        mx += i32::from(mv[0][0]);
        my += i32::from(mv[0][1]);
    }
    if !skip_chroma(s) {
        chroma_4mv_motion(
            s,
            edge_emu_buffer,
            dest_cb,
            dest_cr,
            ref_picture,
            &pix_op[1],
            mx,
            my,
        );
    }
}

// ---------------------------------------------------------------------------
// apply_8x8
// ---------------------------------------------------------------------------

/// `static inline void apply_8x8(...)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_8x8(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dir: i32,
    ref_picture: &[&[u8]; 3],
    qpix_op: &[[QpelMcFunc; 16]; 2],
    pix_op: &[[OpPixelsFunc; 4]; 4],
) {
    let mb_x = s.mb_x;
    let mb_y = s.mb_y;
    let mut mx = 0i32;
    let mut my = 0i32;

    if s.quarter_sample != 0 {
        for i in 0..4 {
            let motion_x = s.mv[dir as usize][i][0];
            let motion_y = s.mv[dir as usize][i][1];

            let mut dxy = ((motion_y & 3) << 2) | (motion_x & 3);
            let mut src_x = mb_x * 16 + (motion_x >> 2) + (i as i32 & 1) * 8;
            let mut src_y = mb_y * 16 + (motion_y >> 2) + (i as i32 >> 1) * 8;

            /* WARNING: do no forget half pels */
            src_x = av_clip(src_x, -16, s.width);
            if src_x == s.width {
                dxy &= !3;
            }
            src_y = av_clip(src_y, -16, s.height);
            if src_y == s.height {
                dxy &= !0b1100;
            }

            let off = src_y as isize * s.linesize + src_x as isize;
            let dest_off = (i & 1) * 8 + (i >> 1) * 8 * s.linesize as usize;
            if (src_x as u32) >= ffmax(s.h_edge_pos - (motion_x & 3) - 7, 0) as u32
                || (src_y as u32) >= ffmax(s.v_edge_pos - (motion_y & 3) - 7, 0) as u32
            {
                (s.vdsp.emulated_edge_mc)(
                    edge_emu_buffer,
                    ref_picture[0],
                    s.linesize,
                    s.linesize,
                    9,
                    9,
                    src_x,
                    src_y,
                    s.h_edge_pos,
                    s.v_edge_pos,
                );
                qpix_op[1][dxy as usize](&mut dest_y[dest_off..], edge_emu_buffer, s.linesize);
            } else {
                debug_assert!(off >= 0);
                qpix_op[1][dxy as usize](
                    &mut dest_y[dest_off..],
                    &ref_picture[0][off as usize..],
                    s.linesize,
                );
            }

            mx += s.mv[dir as usize][i][0] / 2;
            my += s.mv[dir as usize][i][1] / 2;
        }
    } else {
        for i in 0..4 {
            let dest_off = (i & 1) * 8 + (i >> 1) * 8 * s.linesize as usize;
            hpel_motion(
                s,
                edge_emu_buffer,
                &mut dest_y[dest_off..],
                ref_picture[0],
                mb_x * 16 + (i as i32 & 1) * 8,
                mb_y * 16 + (i as i32 >> 1) * 8,
                &pix_op[1],
                s.mv[dir as usize][i][0],
                s.mv[dir as usize][i][1],
            );

            mx += s.mv[dir as usize][i][0];
            my += s.mv[dir as usize][i][1];
        }
    }

    if !skip_chroma(s) {
        chroma_4mv_motion(
            s,
            edge_emu_buffer,
            dest_cb,
            dest_cr,
            ref_picture,
            &pix_op[1],
            mx,
            my,
        );
    }
}

// ---------------------------------------------------------------------------
// mpv_motion_internal
// ---------------------------------------------------------------------------

/// `static av_always_inline void mpv_motion_internal(...)`.
#[allow(clippy::too_many_arguments)]
pub fn mpv_motion_internal(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    obmc_scratchpad: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dir: i32,
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    qpix_op: &[[QpelMcFunc; 16]; 2],
    is_mpeg12: bool,
) {
    let mb_y = s.mb_y;
    // Scratch for the field-picture self-reference (`ref_picture =
    // s->cur_pic.ptr->f->data`). Declared at function scope so the
    // `&cur_ref` reassigned to `ref_picture` outlives every use.
    let mut cur_ref: [&[u8]; 3];

    if !is_mpeg12 && s.obmc != 0 && s.pict_type != picture_type::B {
        apply_obmc(
            s,
            edge_emu_buffer,
            obmc_scratchpad,
            dest_y,
            dest_cb,
            dest_cr,
            ref_picture,
            pix_op,
        );
        return;
    }

    let mut ref_picture = ref_picture;
    let mut pix_op = pix_op;

    match s.mv_type {
        MV_TYPE_16X16 => {
            if CONFIG_MPEG4_DECODER && !is_mpeg12 && s.mcsel != 0 {
                if let Some(f) = s.mpeg4_mcsel_motion {
                    f(s, dest_y, dest_cb, dest_cr, ref_picture);
                }
            } else if !is_mpeg12 && s.quarter_sample != 0 {
                qpel_motion(
                    s,
                    edge_emu_buffer,
                    dest_y,
                    dest_cb,
                    dest_cr,
                    0,
                    0,
                    0,
                    ref_picture,
                    pix_op,
                    qpix_op,
                    s.mv[dir as usize][0][0],
                    s.mv[dir as usize][0][1],
                    16,
                );
            } else if CONFIG_WMV2_DECODER
                && !is_mpeg12
                && s.mspel != 0
                && s.codec_id == AV_CODEC_ID_WMV2
            {
                debug_assert!(s.avctx_is_decoder);
                if let Some(f) = s.mspel_motion {
                    f(
                        s,
                        dest_y,
                        dest_cb,
                        dest_cr,
                        ref_picture,
                        pix_op,
                        s.mv[dir as usize][0][0],
                        s.mv[dir as usize][0][1],
                        16,
                    );
                }
            } else {
                mpeg_motion(
                    s,
                    edge_emu_buffer,
                    dest_y,
                    dest_cb,
                    dest_cr,
                    0,
                    ref_picture,
                    pix_op,
                    s.mv[dir as usize][0][0],
                    s.mv[dir as usize][0][1],
                    16,
                    0,
                    mb_y,
                );
            }
        }
        MV_TYPE_8X8 => {
            if !is_mpeg12 {
                apply_8x8(
                    s,
                    edge_emu_buffer,
                    dest_y,
                    dest_cb,
                    dest_cr,
                    dir,
                    ref_picture,
                    qpix_op,
                    pix_op,
                );
            }
        }
        MV_TYPE_FIELD => {
            // Only MPEG-1/2 can have a picture_structure != PICT_FRAME here.
            if !CONFIG_SMALL {
                debug_assert!(is_mpeg12 || s.picture_structure == PICT_FRAME);
            }
            if (!CONFIG_SMALL && !is_mpeg12) || s.picture_structure == PICT_FRAME {
                if !is_mpeg12 && s.quarter_sample != 0 {
                    for i in 0..2 {
                        qpel_motion(
                            s,
                            edge_emu_buffer,
                            dest_y,
                            dest_cb,
                            dest_cr,
                            1,
                            i,
                            s.field_select[dir as usize][i as usize],
                            ref_picture,
                            pix_op,
                            qpix_op,
                            s.mv[dir as usize][i as usize][0],
                            s.mv[dir as usize][i as usize][1],
                            8,
                        );
                    }
                } else {
                    /* top field */
                    mpeg_motion_field(
                        s,
                        edge_emu_buffer,
                        dest_y,
                        dest_cb,
                        dest_cr,
                        0,
                        s.field_select[dir as usize][0],
                        ref_picture,
                        pix_op,
                        s.mv[dir as usize][0][0],
                        s.mv[dir as usize][0][1],
                        mb_y,
                    );
                    /* bottom field */
                    mpeg_motion_field(
                        s,
                        edge_emu_buffer,
                        dest_y,
                        dest_cb,
                        dest_cr,
                        1,
                        s.field_select[dir as usize][1],
                        ref_picture,
                        pix_op,
                        s.mv[dir as usize][1][0],
                        s.mv[dir as usize][1][1],
                        mb_y,
                    );
                }
            } else {
                debug_assert_eq!(s.out_format, OutputFormat::Mpeg1);
                if s.picture_structure != s.field_select[dir as usize][0] + 1
                    && s.pict_type != picture_type::B
                    && s.first_field == 0
                {
                    cur_ref = [
                        &s.cur_pic.data[0],
                        &s.cur_pic.data[1],
                        &s.cur_pic.data[2],
                    ];
                    ref_picture = &cur_ref;
                }

                mpeg_motion(
                    s,
                    edge_emu_buffer,
                    dest_y,
                    dest_cb,
                    dest_cr,
                    s.field_select[dir as usize][0],
                    ref_picture,
                    pix_op,
                    s.mv[dir as usize][0][0],
                    s.mv[dir as usize][0][1],
                    16,
                    0,
                    mb_y >> 1,
                );
            }
        }
        MV_TYPE_16X8 => {
            if CONFIG_SMALL || is_mpeg12 {
                let mut dest_y = dest_y;
                let mut dest_cb = dest_cb;
                let mut dest_cr = dest_cr;
                for i in 0..2 {
                    let ref2picture: &[&[u8]; 3];

                    if s.picture_structure == s.field_select[dir as usize][i] + 1
                        || s.pict_type == picture_type::B
                        || s.first_field != 0
                    {
                        ref2picture = ref_picture;
                    } else {
                        cur_ref = [
                            &s.cur_pic.data[0],
                            &s.cur_pic.data[1],
                            &s.cur_pic.data[2],
                        ];
                        ref2picture = &cur_ref;
                    }

                    mpeg_motion(
                        s,
                        edge_emu_buffer,
                        dest_y,
                        dest_cb,
                        dest_cr,
                        s.field_select[dir as usize][i],
                        ref2picture,
                        pix_op,
                        s.mv[dir as usize][i][0],
                        s.mv[dir as usize][i][1],
                        8,
                        1,
                        (mb_y & !1) + i as i32,
                    );

                    let dy_off = 16 * s.linesize as usize;
                    let dcb_off = (16 >> s.chroma_y_shift) * s.uvlinesize as usize;
                    dest_y = &mut dest_y[dy_off..];
                    dest_cb = &mut dest_cb[dcb_off..];
                    dest_cr = &mut dest_cr[dcb_off..];
                }
            } else {
                unreachable!("MV_TYPE_16X8 is only used by MPEG-1/2");
            }
        }
        MV_TYPE_DMV => {
            if CONFIG_SMALL || is_mpeg12 {
                if s.picture_structure == PICT_FRAME {
                    for i in 0..2 {
                        for j in 0..2 {
                            mpeg_motion_field(
                                s,
                                edge_emu_buffer,
                                dest_y,
                                dest_cb,
                                dest_cr,
                                j,
                                j ^ i,
                                ref_picture,
                                pix_op,
                                s.mv[dir as usize][(2 * i + j) as usize][0],
                                s.mv[dir as usize][(2 * i + j) as usize][1],
                                mb_y,
                            );
                        }
                        pix_op = &s.hdsp.avg_pixels_tab;
                    }
                } else {
                    for i in 0..2 {
                        mpeg_motion(
                            s,
                            edge_emu_buffer,
                            dest_y,
                            dest_cb,
                            dest_cr,
                            i32::from(s.picture_structure != i + 1),
                            ref_picture,
                            pix_op,
                            s.mv[dir as usize][(2 * i) as usize][0],
                            s.mv[dir as usize][(2 * i) as usize][1],
                            16,
                            0,
                            mb_y >> 1,
                        );

                        // after put we make avg of the same block
                        pix_op = &s.hdsp.avg_pixels_tab;

                        /* opposite parity is always in the same frame if this is
                         * second field */
                        if s.first_field == 0 {
                            cur_ref = [
                                &s.cur_pic.data[0],
                                &s.cur_pic.data[1],
                                &s.cur_pic.data[2],
                            ];
                            ref_picture = &cur_ref;
                        }
                    }
                }
            } else {
                unreachable!("MV_TYPE_DMV is only used by MPEG-1/2");
            }
        }
        _ => unreachable!("No other mpegvideo MV types exist"),
    }
}

// ---------------------------------------------------------------------------
// ff_mpv_motion
// ---------------------------------------------------------------------------

/// `void ff_mpv_motion(MpegEncContext *s, uint8_t *dest_y, uint8_t *dest_cb,
/// uint8_t *dest_cr, int dir, uint8_t *const *ref_picture,
/// const op_pixels_func (*pix_op)[4], const qpel_mc_func (*qpix_op)[16])`.
///
/// Motion compensation of a single macroblock. The motion vectors are taken
/// from `s.mv` and the MV type from `s.mv_type`.
#[allow(clippy::too_many_arguments)]
pub fn ff_mpv_motion(
    s: &MpegEncContext,
    edge_emu_buffer: &mut [u8],
    obmc_scratchpad: &mut [u8],
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    dir: i32,
    ref_picture: &[&[u8]; 3],
    pix_op: &[[OpPixelsFunc; 4]; 4],
    qpix_op: &[[QpelMcFunc; 16]; 2],
) {
    debug_assert!(
        s.out_format == OutputFormat::Mpeg1
            || s.out_format == OutputFormat::H263
            || s.out_format == OutputFormat::H261
    );
    prefetch_motion(s, ref_picture, dir);

    if !CONFIG_SMALL && s.out_format == OutputFormat::Mpeg1 {
        mpv_motion_internal(
            s,
            edge_emu_buffer,
            obmc_scratchpad,
            dest_y,
            dest_cb,
            dest_cr,
            dir,
            ref_picture,
            pix_op,
            qpix_op,
            true,
        );
    } else {
        mpv_motion_internal(
            s,
            edge_emu_buffer,
            obmc_scratchpad,
            dest_y,
            dest_cb,
            dest_cr,
            dir,
            ref_picture,
            pix_op,
            qpix_op,
            false,
        );
    }
}

// ---------------------------------------------------------------------------
// unit tests (the full oracle suite lives in
// tests/oracle_video_mpegvideo_motion.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H263;

    fn ctx(width: i32, height: i32) -> MpegEncContext {
        let mut s = MpegEncContext::default();
        s.width = width;
        s.height = height;
        s.out_format = OutputFormat::H263;
        s.codec_id = AV_CODEC_ID_H263;
        s.h_edge_pos = width;
        s.v_edge_pos = height;
        s.linesize = width as isize;
        s.uvlinesize = (width / 2) as isize;
        s.mb_width = (width + 15) / 16;
        s.mb_height = (height + 15) / 16;
        s.mb_stride = s.mb_width + 1;
        s.b8_stride = 2 * s.mb_width + 1;
        s.chroma_x_shift = 1;
        s.chroma_y_shift = 1;
        s.picture_structure = PICT_FRAME;
        s.cur_pic.linesize = [s.linesize, s.uvlinesize, s.uvlinesize];
        s
    }

    /// Zero-MV 16x16 `put` copies the reference block verbatim.
    #[test]
    fn mpegvideo_motion_zero_mv_put_copy() {
        let s = ctx(32, 32);
        let mut sc = ScratchpadContext::new(32);
        let mut ref_y = vec![0u8; 64 * 32];
        let mut ref_u = vec![0u8; 32 * 16];
        let mut ref_v = vec![0u8; 32 * 16];
        for (i, b) in ref_y.iter_mut().enumerate() {
            *b = (i * 7) as u8;
        }
        for (i, b) in ref_u.iter_mut().enumerate() {
            *b = (i * 3) as u8;
        }
        for (i, b) in ref_v.iter_mut().enumerate() {
            *b = (i * 5) as u8;
        }
        let mut dst_y = vec![0u8; 64 * 32];
        let mut dst_u = vec![0u8; 32 * 16];
        let mut dst_v = vec![0u8; 32 * 16];
        let rp: [&[u8]; 3] = [&ref_y, &ref_u, &ref_v];
        let pix = &s.hdsp.put_pixels_tab;
        let qp = &s.qdsp.put_qpel_pixels_tab;
        ff_mpv_motion(
            &s,
            &mut sc.edge_emu_buffer,
            &mut sc.obmc_scratchpad,
            &mut dst_y,
            &mut dst_u,
            &mut dst_v,
            0,
            &rp,
            pix,
            qp,
        );
        for y in 0..16 {
            assert_eq!(
                &dst_y[y * 32..y * 32 + 16],
                &ref_y[y * 32..y * 32 + 16],
                "luma row {y}"
            );
        }
        for y in 0..8 {
            assert_eq!(&dst_u[y * 16..y * 16 + 8], &ref_u[y * 16..y * 16 + 8]);
            assert_eq!(&dst_v[y * 16..y * 16 + 8], &ref_v[y * 16..y * 16 + 8]);
        }
    }

    /// `ff_h263_round_chroma` matches the C table.
    #[test]
    fn mpegvideo_motion_round_chroma() {
        for x in -64..=64 {
            let want = {
                const TAB: [i32; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1];
                TAB[(x & 0xf) as usize] + (x >> 3)
            };
            assert_eq!(ff_h263_round_chroma(x), want, "x={x}");
        }
    }
}
