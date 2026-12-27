//! VP9 reconstruction - literal port of FFmpeg release/9.1
//! `libavcodec/vp9recon.c` plus its `vp9_mc_template.c` include and the
//! scalar (`_c`) kernels of `libavcodec/vp9dsp_template.c` /
//! `libavcodec/videodsp_template.c` it depends on.
//!
//! # Coverage
//!
//! * `check_intra_mode()` / `intra_recon()` and the `ff_vp9_intra_recon_*bpp`
//!   entry points: top/left reference assembly (including the
//!   `intra_pred_data` pre-loopfilter cache), mode conversion at tile edges,
//!   intra prediction and inverse-transform add for luma and chroma.
//! * `mc_luma_unscaled()` / `mc_chroma_unscaled()` / `mc_luma_scaled()` /
//!   `mc_chroma_scaled()`: sub-pel motion compensation, emulated-edge
//!   overhang handling and the libvpx-compatible scaled-MV rounding bugs.
//! * `inter_pred()` (the `vp9_mc_template.c` body, both `SCALED` instantiations)
//!   and `inter_recon()` / `ff_vp9_inter_recon_*bpp`: single/compound
//!   reference reconstruction plus the residual transform add.
//! * Scalar DSP: all 10 intra predictors (+ the 5 DC/edge variants) for
//!   4x4/8x8/16x16/32x32, the DCT/ADST/WHT inverse transforms, the
//!   8-tap smooth/regular/sharp and bilinear put/avg MC filters (h/v/hv),
//!   and their scaled counterparts.
//!
//! # Mapping onto safe Rust
//!
//! The C code is pointer-heavy.  This port keeps the C structure but uses
//! safe abstractions:
//!
//! * `VP9TileData.s` is an `Rc<RefCell<VP9Context>>` (the C `const VP9Context *s`).
//! * `VP9TileData.dst[]` / `block` / `uvblock` / `eob` are byte offsets into
//!   owned buffers instead of raw pointers.  `block`/`uvblock` keep the C
//!   byte layout (`int16_t` coefficients for 8-bit, `int32_t` for 10/12-bit).
//! * Frame planes (`AVFrame`) carry a 64-pixel guard margin on every side;
//!   the picture origin is `(PIXEL_MARGIN, PIXEL_MARGIN)`.  Reads outside the
//!   visible area are clamped to the visible edge (equivalent to the edge
//!   extension the C decoder relies on); writes into the margin are kept
//!   in-bounds by the allocation.
//! * `ff_progress_frame_await()` is a no-op: this port is single-threaded, so
//!   the progress contract is vacuous.
//! * `s->vdsp.emulated_edge_mc` is `rustmpeg_codec_core::videodsp`'s
//!   `emulated_edge_mc_8` / `emulated_edge_mc_16` (the C reference path).
//!
//! # Bit exactness
//!
//! All integer math mirrors the C source: two's-complement wrapping where C
//! wraps, arithmetic shifts, and the exact rounding constants.  The inverse
//! transforms accumulate in `i64` (the C 8-bit path uses `int`, which does not
//! overflow for valid VP9 coefficients; the 10/12-bit path uses `int64_t`).
//! Transform outputs are truncated to the C coefficient width (`int16_t` for
//! 8-bit, `int32_t` for 10/12-bit) exactly like the C `dctcoef` arrays.
//!
//! # Documented limits
//!
//! * Only the scalar C DSP is provided (no SIMD dispatch yet); it is the
//!   reference implementation the SIMD kernels must match bit-for-bit.
//! * `ARCH_AARCH64 || ARCH_ARM` emulated-edge trigger conditions in the MC
//!   helpers are compiled out (x86 host); the plain `x < 3 || y < 3 ||
//!   x + 4 > w - bw || y + 5 > h - bh` conditions are kept.
//! * 10/12-bit (profile 2/3) reconstruction is implemented but the main
//!   decoder in `vp9.rs` rejects those profiles with `AVERROR_PATCHWELCOME`.
//! * The C `tmp_y` / `tmp_uv` emulated-overhang scratch buffers are not used:
//!   the guard margin absorbs the overhang instead (same visible pixels).

#![allow(clippy::all)]
#![allow(non_upper_case_globals)]

use std::cell::RefCell;
use std::fmt::Debug;
use std::rc::Rc;

use rustmpeg_codec_core::videodsp::VideoDSPContext;

// ============================================================================
// Constants (vp9.h / vp9shared.h / vp9dec.h)
// ============================================================================

// enum TxfmMode
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const N_TXFM_SIZES: usize = 4;
pub const TX_SWITCHABLE: usize = N_TXFM_SIZES;

// enum TxfmType
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TxfmType {
    DctDct = 0,
    DctAdst = 1,
    AdstDct = 2,
    AdstAdst = 3,
}
pub const N_TXFM_TYPES: usize = 4;

// enum IntraPredMode
pub const VERT_PRED: u8 = 0;
pub const HOR_PRED: u8 = 1;
pub const DC_PRED: u8 = 2;
pub const DIAG_DOWN_LEFT_PRED: u8 = 3;
pub const DIAG_DOWN_RIGHT_PRED: u8 = 4;
pub const VERT_RIGHT_PRED: u8 = 5;
pub const HOR_DOWN_PRED: u8 = 6;
pub const VERT_LEFT_PRED: u8 = 7;
pub const HOR_UP_PRED: u8 = 8;
pub const TM_VP8_PRED: u8 = 9;
pub const LEFT_DC_PRED: u8 = 10;
pub const TOP_DC_PRED: u8 = 11;
pub const DC_128_PRED: u8 = 12;
pub const DC_127_PRED: u8 = 13;
pub const DC_129_PRED: u8 = 14;
pub const N_INTRA_PRED_MODES: usize = 15;

// enum FilterMode
pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const N_FILTERS: usize = 4;
pub const FILTER_SWITCHABLE: usize = N_FILTERS;

// enum BlockSize (vp9shared.h)
pub const BS_64x64: usize = 0;
pub const BS_64x32: usize = 1;
pub const BS_32x64: usize = 2;
pub const BS_32x32: usize = 3;
pub const BS_32x16: usize = 4;
pub const BS_16x32: usize = 5;
pub const BS_16x16: usize = 6;
pub const BS_16x8: usize = 7;
pub const BS_8x16: usize = 8;
pub const BS_8x8: usize = 9;
pub const BS_8x4: usize = 10;
pub const BS_4x8: usize = 11;
pub const BS_4x4: usize = 12;
pub const N_BS_SIZES: usize = 13;

// enum BlockLevel / BlockPartition (vp9shared.h)
pub const BL_64X64: usize = 0;
pub const BL_32X32: usize = 1;
pub const BL_16X16: usize = 2;
pub const BL_8X8: usize = 3;
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_H: usize = 1;
pub const PARTITION_V: usize = 2;
pub const PARTITION_SPLIT: usize = 3;

// vp9shared.h
pub const CUR_FRAME: usize = 0;
pub const REF_FRAME_MVPAIR: usize = 1;
pub const REF_FRAME_SEGMAP: usize = 2;
pub const BLANK_FRAME: usize = 3;
pub const REF_INVALID_SCALE: u16 = 0xFFFF;

/// Guard pixels around every plane (see module docs).
const PIXEL_MARGIN: usize = 64;

// ============================================================================
// Pixel trait: 8-bit (u8) and 10/12-bit (u16) instantiations
// ============================================================================

/// The C `dctint` transform intermediate type: `int` for 8-bit and `int64_t`
/// for 10/12-bit (see `vp9dsp_8bpp.c` / `vp9dsp_10bpp.c` / `vp9dsp_12bpp.c`).
/// All operations wrap two's-complement exactly like the C unsigned/signed
/// arithmetic they mirror.
pub trait DctInt: Copy + Clone + Debug {
    fn from_i32(v: i32) -> Self;
    fn from_i64(v: i64) -> Self;
    fn to_i64(self) -> i64;
    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_sub(self, rhs: Self) -> Self;
    fn wrapping_mul(self, rhs: Self) -> Self;
    fn wrapping_neg(self) -> Self;
    fn shl(self, rhs: u32) -> Self;
    fn shr(self, rhs: u32) -> Self;
}

impl DctInt for i32 {
    #[inline]
    fn from_i32(v: i32) -> Self {
        v
    }
    #[inline]
    fn from_i64(v: i64) -> Self {
        v as i32
    }
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[inline]
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[inline]
    fn wrapping_mul(self, rhs: Self) -> Self {
        self.wrapping_mul(rhs)
    }
    #[inline]
    fn wrapping_neg(self) -> Self {
        self.wrapping_neg()
    }
    #[inline]
    fn shl(self, rhs: u32) -> Self {
        self.wrapping_shl(rhs)
    }
    #[inline]
    fn shr(self, rhs: u32) -> Self {
        self.wrapping_shr(rhs)
    }
}

impl DctInt for i64 {
    #[inline]
    fn from_i32(v: i32) -> Self {
        i64::from(v)
    }
    #[inline]
    fn from_i64(v: i64) -> Self {
        v
    }
    #[inline]
    fn to_i64(self) -> i64 {
        self
    }
    #[inline]
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[inline]
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[inline]
    fn wrapping_mul(self, rhs: Self) -> Self {
        self.wrapping_mul(rhs)
    }
    #[inline]
    fn wrapping_neg(self) -> Self {
        self.wrapping_neg()
    }
    #[inline]
    fn shl(self, rhs: u32) -> Self {
        self.wrapping_shl(rhs)
    }
    #[inline]
    fn shr(self, rhs: u32) -> Self {
        self.wrapping_shr(rhs)
    }
}

/// A VP9 pixel type.  The C `bit_depth_template.c` instantiates the DSP for
/// `BIT_DEPTH == 8` (`uint8_t`) and `BIT_DEPTH > 8` (`uint16_t`).
pub trait Pixel: Copy + Clone + Default + PartialEq + Eq + Debug {
    /// `sizeof(pixel)` (1 or 2).
    const BYTES: usize;
    /// The C `dctint` intermediate type (`int` / `int64_t`).
    type DctInt: DctInt;
    /// `BIT_DEPTH` (8, 10 or 12); only used for the 16-bit clip range.
    fn read(buf: &[u8], off: usize) -> Self;
    fn write(buf: &mut [u8], off: usize, v: Self);
    /// `av_clip_pixel()` / `av_clip_uintp2(a, bpp)`.
    fn clip_i64(v: i64, bpp: u32) -> Self;
    fn from_u8(v: u8) -> Self;
    fn from_u64(v: u64) -> Self;
    fn to_i64(self) -> i64;
    fn to_u32(self) -> u32;
    /// `rnd_avg_pixel4` / `(a + b + 1) >> 1`.
    fn avg(a: Self, b: Self) -> Self;
    /// Read coefficient `i` (sign-extended) from the raw byte buffer.
    fn coef_read(buf: &[u8], i: usize) -> i64;
    /// Write coefficient `i` (truncated to the C `dctcoef` width).
    fn coef_write(buf: &mut [u8], i: usize, v: i64);
    /// Truncate an intermediate to the C `dctcoef` width.
    fn coef_trunc(v: i64) -> i64;
}

impl Pixel for u8 {
    const BYTES: usize = 1;
    type DctInt = i32;

    #[inline]
    fn read(buf: &[u8], off: usize) -> Self {
        buf[off]
    }
    #[inline]
    fn write(buf: &mut [u8], off: usize, v: Self) {
        buf[off] = v;
    }
    #[inline]
    fn clip_i64(v: i64, _bpp: u32) -> Self {
        v.clamp(0, 255) as u8
    }
    #[inline]
    fn from_u8(v: u8) -> Self {
        v
    }
    #[inline]
    fn from_u64(v: u64) -> Self {
        v as u8
    }
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline]
    fn avg(a: Self, b: Self) -> Self {
        ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
    }
    #[inline]
    fn coef_read(buf: &[u8], i: usize) -> i64 {
        i64::from(i16::from_ne_bytes([buf[2 * i], buf[2 * i + 1]]))
    }
    #[inline]
    fn coef_write(buf: &mut [u8], i: usize, v: i64) {
        let b = (v as i16).to_ne_bytes();
        buf[2 * i] = b[0];
        buf[2 * i + 1] = b[1];
    }
    #[inline]
    fn coef_trunc(v: i64) -> i64 {
        i64::from(v as i16)
    }
}

impl Pixel for u16 {
    const BYTES: usize = 2;
    type DctInt = i64;

    #[inline]
    fn read(buf: &[u8], off: usize) -> Self {
        u16::from_ne_bytes([buf[off], buf[off + 1]])
    }
    #[inline]
    fn write(buf: &mut [u8], off: usize, v: Self) {
        let b = v.to_ne_bytes();
        buf[off] = b[0];
        buf[off + 1] = b[1];
    }
    #[inline]
    fn clip_i64(v: i64, bpp: u32) -> Self {
        let max = (1i64 << bpp) - 1;
        v.clamp(0, max) as u16
    }
    #[inline]
    fn from_u8(v: u8) -> Self {
        u16::from(v)
    }
    #[inline]
    fn from_u64(v: u64) -> Self {
        v as u16
    }
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline]
    fn avg(a: Self, b: Self) -> Self {
        ((u32::from(a) + u32::from(b) + 1) >> 1) as u16
    }
    #[inline]
    fn coef_read(buf: &[u8], i: usize) -> i64 {
        i64::from(i32::from_ne_bytes([
            buf[4 * i],
            buf[4 * i + 1],
            buf[4 * i + 2],
            buf[4 * i + 3],
        ]))
    }
    #[inline]
    fn coef_write(buf: &mut [u8], i: usize, v: i64) {
        let b = (v as i32).to_ne_bytes();
        buf[4 * i] = b[0];
        buf[4 * i + 1] = b[1];
        buf[4 * i + 2] = b[2];
        buf[4 * i + 3] = b[3];
    }
    #[inline]
    fn coef_trunc(v: i64) -> i64 {
        i64::from(v as i32)
    }
}

// ============================================================================
// Basic data structures (vp9shared.h / vp9dec.h / progressframe.h)
// ============================================================================

/// `VP9mv` - packed `{ int16_t x, y }`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Vp9Mv {
    pub x: i16,
    pub y: i16,
}

/// `VP9Block`.
#[derive(Clone, Copy, Default)]
pub struct Vp9Block {
    pub seg_id: u8,
    pub intra: u8,
    pub comp: u8,
    pub ref_: [u8; 2],
    pub mode: [u8; 4],
    pub uvmode: u8,
    pub skip: u8,
    pub filter: usize,
    pub mv: [[Vp9Mv; 2]; 4],
    pub bs: usize,
    pub tx: usize,
    pub uvtx: usize,
    pub bl: usize,
    pub bp: usize,
}

impl Debug for Vp9Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vp9Block")
            .field("seg_id", &self.seg_id)
            .field("intra", &self.intra)
            .field("comp", &self.comp)
            .field("ref_", &self.ref_)
            .field("mode", &self.mode)
            .field("uvmode", &self.uvmode)
            .field("skip", &self.skip)
            .field("filter", &self.filter)
            .field("mv", &self.mv)
            .field("bs", &self.bs)
            .field("tx", &self.tx)
            .field("uvtx", &self.uvtx)
            .field("bl", &self.bl)
            .field("bp", &self.bp)
            .finish()
    }
}

/// `AVFrame` subset used by the reconstruction: visible dimensions plus three
/// byte planes with a `PIXEL_MARGIN` guard on every side.  `linesize` is in
/// bytes; the picture origin is at `(PIXEL_MARGIN, PIXEL_MARGIN)`.
pub struct AvFrame {
    pub width: i32,
    pub height: i32,
    pub data: [Vec<u8>; 3],
    pub linesize: [usize; 3],
}

impl AvFrame {
    /// `av_frame_get_buffer()`-style allocation for `bpp`-bit 4:2:0-ish planes.
    /// `cw`/`ch` are the chroma plane dimensions.
    pub fn new(width: i32, height: i32, cw: i32, ch: i32) -> Self {
        let mut data = [Vec::new(), Vec::new(), Vec::new()];
        let mut linesize = [0usize; 3];
        for (p, (w, h)) in [(width, height), (cw, ch), (cw, ch)].into_iter().enumerate() {
            let ls = w as usize + 2 * PIXEL_MARGIN;
            linesize[p] = ls;
            data[p] = vec![0u8; ls * (h as usize + 2 * PIXEL_MARGIN)];
        }
        Self {
            width,
            height,
            data,
            linesize,
        }
    }

    /// Byte offset of visible pixel `(x, y)` in plane `p` (origin at the margin).
    #[inline]
    pub fn off(&self, p: usize, x: usize, y: usize) -> usize {
        (y + PIXEL_MARGIN) * self.linesize[p] + x + PIXEL_MARGIN
    }

    /// Clamped read of a `P` pixel at visible coordinates `(x, y)`.
    #[inline]
    pub fn get_clamped<P: Pixel>(&self, p: usize, x: isize, y: isize) -> P {
        let w = self.width as isize;
        let h = self.height as isize;
        let x = x.clamp(0, w - 1) as usize;
        let y = y.clamp(0, h - 1) as usize;
        let off = self.off(p, x, y);
        P::read(&self.data[p], off)
    }
}

impl Debug for AvFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AvFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("linesize", &self.linesize)
            .finish()
    }
}

/// `ProgressFrame` (progressframe.h).  Single-threaded: `await` is a no-op.
#[derive(Clone)]
pub struct ProgressFrame {
    pub f: Rc<RefCell<AvFrame>>,
}

impl Debug for ProgressFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProgressFrame").finish_non_exhaustive()
    }
}

/// `ff_progress_frame_await()`: no-op in the single-threaded port.
pub fn ff_progress_frame_await(_f: &ProgressFrame, _progress: i32) {}

/// `VP9Frame` (vp9shared.h): the parts the reconstruction touches.
#[derive(Clone)]
pub struct Vp9Frame {
    pub tf: ProgressFrame,
}

impl Debug for Vp9Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vp9Frame").finish_non_exhaustive()
    }
}

/// `VP9Context` subset used by `vp9recon.c`.
pub struct Vp9Context<P: Pixel> {
    pub ss_h: u8,
    pub ss_v: u8,
    pub bpp: u8,
    pub bytesperpixel: u8,
    pub cols: usize,
    pub rows: usize,
    pub lossless: bool,
    pub refidx: [u8; 3],
    pub frames: [Vp9Frame; 4],
    pub refs: [ProgressFrame; 8],
    pub dsp: Vp9Dsp,
    pub vdsp: VideoDSPContext,
    pub intra_pred_data: Vec<u8>,
    pub mvscale: [[u16; 2]; 3],
    pub mvstep: [[u8; 2]; 3],
    pub _marker: std::marker::PhantomData<P>,
}

impl<P: Pixel> Debug for Vp9Context<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vp9Context")
            .field("ss_h", &self.ss_h)
            .field("ss_v", &self.ss_v)
            .field("bpp", &self.bpp)
            .field("cols", &self.cols)
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

impl<P: Pixel> Vp9Context<P> {
    /// `ipd_off()` from the reference decoder: offset of plane `p` in the
    /// flat `intra_pred_data` cache (`3 * 8 * cols` bytes).
    #[inline]
    pub fn ipd_off(&self, p: usize) -> usize {
        p * 8 * self.cols
    }
}

/// `VP9TileData` subset used by `vp9recon.c`.
pub struct Vp9TileData<P: Pixel> {
    pub s: Rc<RefCell<Vp9Context<P>>>,
    pub row: usize,
    pub col: usize,
    pub tile_col_start: usize,
    pub b: Vp9Block,
    /// Byte offsets of the block origin in the current frame planes
    /// (the C `uint8_t *dst[3]`).
    pub dst_off: [usize; 3],
    pub y_stride: usize,
    pub uv_stride: usize,
    /// Raw coefficient buffers (C `int16_t *block`, `int16_t *uvblock[2]`).
    pub block: Vec<u8>,
    pub uvblock: [Vec<u8>; 2],
    pub eob: [u16; 16 * 16],
    pub uveob: [[u16; 8 * 8]; 2],
    /// C `DECLARE_ALIGNED(32, uint8_t, edge_emu_buffer)[135 * 144 * 2]`.
    pub edge_emu_buffer: Vec<u8>,
    pub error_info: i32,
}

impl<P: Pixel> Debug for Vp9TileData<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vp9TileData")
            .field("row", &self.row)
            .field("col", &self.col)
            .field("b", &self.b)
            .finish_non_exhaustive()
    }
}

impl<P: Pixel> Vp9TileData<P> {
    pub fn new(s: Rc<RefCell<Vp9Context<P>>>) -> Self {
        Self {
            s,
            row: 0,
            col: 0,
            tile_col_start: 0,
            b: Vp9Block::default(),
            dst_off: [0; 3],
            y_stride: 0,
            uv_stride: 0,
            block: vec![0u8; 64 * 64 * 2 * P::BYTES],
            uvblock: [
                vec![0u8; 64 * 64 * 2 * P::BYTES],
                vec![0u8; 64 * 64 * 2 * P::BYTES],
            ],
            eob: [0; 16 * 16],
            uveob: [[0; 8 * 8]; 2],
            edge_emu_buffer: vec![0u8; 135 * 144 * 2],
            error_info: 0,
        }
    }
}

// ============================================================================
// Static tables (vp9data.c / vp9recon.c)
// ============================================================================

/// `ff_vp9_bwh_tab[2][N_BS_SIZES][2]`.
pub const BWH_TAB: [[[u8; 2]; N_BS_SIZES]; 2] = [
    [
        [16, 16],
        [16, 8],
        [8, 16],
        [8, 8],
        [8, 4],
        [4, 8],
        [4, 4],
        [4, 2],
        [2, 4],
        [2, 2],
        [2, 1],
        [1, 2],
        [1, 1],
    ],
    [
        [8, 8],
        [8, 4],
        [4, 8],
        [4, 4],
        [4, 2],
        [2, 4],
        [2, 2],
        [2, 1],
        [1, 2],
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
    ],
];

/// `ff_vp9_intra_txfm_type[14]` (vp9data.c).
pub const INTRA_TXFM_TYPE: [TxfmType; 14] = [
    TxfmType::AdstDct,     // VERT_PRED
    TxfmType::DctAdst,     // HOR_PRED
    TxfmType::DctDct,      // DC_PRED
    TxfmType::DctDct,      // DIAG_DOWN_LEFT_PRED
    TxfmType::AdstAdst,    // DIAG_DOWN_RIGHT_PRED
    TxfmType::DctAdst,     // VERT_RIGHT_PRED
    TxfmType::DctAdst,     // HOR_DOWN_PRED
    TxfmType::DctAdst,     // VERT_LEFT_PRED
    TxfmType::DctAdst,     // HOR_UP_PRED
    TxfmType::AdstAdst,    // TM_VP8_PRED
    TxfmType::DctDct,      // NEARESTMV
    TxfmType::DctDct,      // NEARMV
    TxfmType::DctDct,      // ZEROMV
    TxfmType::DctDct,      // NEWMV
];

/// `mode_conv[10][2 /* have_left */][2 /* have_top */]` (vp9recon.c).
pub const MODE_CONV: [[[u8; 2]; 2]; 10] = [
    [[DC_127_PRED, VERT_PRED], [DC_127_PRED, VERT_PRED]],
    [[DC_129_PRED, DC_129_PRED], [HOR_PRED, HOR_PRED]],
    [[DC_128_PRED, TOP_DC_PRED], [LEFT_DC_PRED, DC_PRED]],
    [
        [DC_127_PRED, DIAG_DOWN_LEFT_PRED],
        [DC_127_PRED, DIAG_DOWN_LEFT_PRED],
    ],
    [
        [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED],
        [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED],
    ],
    [
        [VERT_RIGHT_PRED, VERT_RIGHT_PRED],
        [VERT_RIGHT_PRED, VERT_RIGHT_PRED],
    ],
    [
        [HOR_DOWN_PRED, HOR_DOWN_PRED],
        [HOR_DOWN_PRED, HOR_DOWN_PRED],
    ],
    [
        [DC_127_PRED, VERT_LEFT_PRED],
        [DC_127_PRED, VERT_LEFT_PRED],
    ],
    [[DC_129_PRED, DC_129_PRED], [HOR_UP_PRED, HOR_UP_PRED]],
    [[DC_129_PRED, VERT_PRED], [HOR_PRED, TM_VP8_PRED]],
];

// `edges[N_INTRA_PRED_MODES]` bitflags (vp9recon.c).
pub const EDGE_LEFT: u8 = 1;
pub const EDGE_TOP: u8 = 2;
pub const EDGE_TOPLEFT: u8 = 4;
pub const EDGE_TOPRIGHT: u8 = 8;
pub const EDGE_INVERT_LEFT: u8 = 16;

pub const EDGES: [u8; N_INTRA_PRED_MODES] = [
    EDGE_TOP,                          // VERT_PRED
    EDGE_LEFT,                         // HOR_PRED
    EDGE_TOP | EDGE_LEFT,              // DC_PRED
    EDGE_TOP | EDGE_TOPRIGHT,          // DIAG_DOWN_LEFT_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT, // DIAG_DOWN_RIGHT_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT, // VERT_RIGHT_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT, // HOR_DOWN_PRED
    EDGE_TOP | EDGE_TOPRIGHT,          // VERT_LEFT_PRED
    EDGE_LEFT | EDGE_INVERT_LEFT,      // HOR_UP_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT, // TM_VP8_PRED
    EDGE_LEFT,                         // LEFT_DC_PRED
    EDGE_TOP,                          // TOP_DC_PRED
    0,                                 // DC_128_PRED
    0,                                 // DC_127_PRED
    0,                                 // DC_129_PRED
];

/// `bwlog_tab[2][N_BS_SIZES]` (vp9_mc_template.c).
pub const BWLOG_TAB: [[u8; N_BS_SIZES]; 2] = [
    [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
    [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4],
];

/// `ff_vp9_subpel_filters[3][16][8]` (vp9dsp.c).
pub const SUBPEL_FILTERS: [[[i16; 8]; 16]; 3] = [
    // FILTER_8TAP_REGULAR
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 1, -5, 126, 8, -3, 1, 0],
        [-1, 3, -10, 122, 18, -6, 2, 0],
        [-1, 4, -13, 118, 27, -9, 3, -1],
        [-1, 4, -16, 112, 37, -11, 4, -1],
        [-1, 5, -18, 105, 48, -14, 4, -1],
        [-1, 5, -19, 97, 58, -16, 5, -1],
        [-1, 6, -19, 88, 68, -18, 5, -1],
        [-1, 6, -19, 78, 78, -19, 6, -1],
        [-1, 5, -18, 68, 88, -19, 6, -1],
        [-1, 5, -16, 58, 97, -19, 5, -1],
        [-1, 4, -14, 48, 105, -18, 5, -1],
        [-1, 4, -11, 37, 112, -16, 4, -1],
        [-1, 3, -9, 27, 118, -13, 4, -1],
        [0, 2, -6, 18, 122, -10, 3, -1],
        [0, 1, -3, 8, 126, -5, 1, 0],
    ],
    // FILTER_8TAP_SHARP
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-1, 3, -7, 127, 8, -3, 1, 0],
        [-2, 5, -13, 125, 17, -6, 3, -1],
        [-3, 7, -17, 121, 27, -10, 5, -2],
        [-4, 9, -20, 115, 37, -13, 6, -2],
        [-4, 10, -23, 108, 48, -16, 8, -3],
        [-4, 10, -24, 100, 59, -19, 9, -3],
        [-4, 11, -24, 90, 70, -21, 10, -4],
        [-4, 11, -23, 80, 80, -23, 11, -4],
        [-4, 10, -21, 70, 90, -24, 11, -4],
        [-3, 9, -19, 59, 100, -24, 10, -4],
        [-3, 8, -16, 48, 108, -23, 10, -4],
        [-2, 6, -13, 37, 115, -20, 9, -4],
        [-2, 5, -10, 27, 121, -17, 7, -3],
        [-1, 3, -6, 17, 125, -13, 5, -2],
        [0, 1, -3, 8, 127, -7, 3, -1],
    ],
    // FILTER_8TAP_SMOOTH
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-3, -1, 32, 64, 38, 1, -3, 0],
        [-2, -2, 29, 63, 41, 2, -3, 0],
        [-2, -2, 26, 63, 43, 4, -4, 0],
        [-2, -3, 24, 62, 46, 5, -4, 0],
        [-2, -3, 21, 60, 49, 7, -4, 0],
        [-1, -4, 18, 59, 51, 9, -4, 0],
        [-1, -4, 16, 57, 53, 12, -4, -1],
        [-1, -4, 14, 55, 55, 14, -4, -1],
        [-1, -4, 12, 53, 57, 16, -4, -1],
        [0, -4, 9, 51, 59, 18, -4, -1],
        [0, -4, 7, 49, 60, 21, -3, -2],
        [0, -4, 5, 46, 62, 24, -3, -2],
        [0, -4, 4, 43, 63, 26, -2, -2],
        [0, -3, 2, 41, 63, 29, -2, -2],
        [0, -3, 1, 38, 64, 32, -1, -3],
    ],
];

// ============================================================================
// DSP helpers
// ============================================================================

#[inline]
fn top_at<P: Pixel>(a: &[u8], i: isize) -> P {
    // C: `uint8_t *a = &a_buf[32];` so top[i] is a_buf[32 + i] and
    // top[-1] is a_buf[31] (byte offset 32 - sizeof(pixel)).
    let off = 32 + i * P::BYTES as isize;
    debug_assert!(off >= 0, "top[-1] underflow");
    P::read(a, off as usize)
}

#[inline]
fn left_at<P: Pixel>(l: &[u8], i: usize) -> P {
    P::read(l, i * P::BYTES)
}

#[inline]
fn dst_off(stride: usize, x: usize, y: usize, bpp: usize) -> usize {
    y * stride + x * bpp
}

// ============================================================================
// Intra predictors (vp9dsp_template.c)
//
// `top` is the C `a_buf` (96 bytes); `top[i]` = top_at(top, i).
// `left` is the C `l` buffer (64 bytes).
// ============================================================================

pub fn intra_vert<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, top: &[u8]) {
    for y in 0..size {
        for x in 0..size {
            let v = top_at::<P>(top, x as isize);
            P::write(dst, dst_off(stride, x, y, P::BYTES), v);
        }
    }
}

pub fn intra_hor<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, left: &[u8]) {
    for y in 0..size {
        let v = left_at::<P>(left, size - 1 - y);
        for x in 0..size {
            P::write(dst, dst_off(stride, x, y, P::BYTES), v);
        }
    }
}

pub fn intra_tm<P: Pixel>(
    _bpp: u32,
    size: usize,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    let tl = top_at::<P>(top, -1).to_i64();
    for y in 0..size {
        let l_m_tl = left_at::<P>(left, size - 1 - y).to_i64() - tl;
        for x in 0..size {
            let v = top_at::<P>(top, x as isize).to_i64() + l_m_tl;
            let off = dst_off(stride, x, y, P::BYTES);
            P::write(dst, off, P::clip_i64(v, _bpp));
        }
    }
}

pub fn intra_dc<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, left: &[u8], top: &[u8]) {
    let mut sum = 0i64;
    for i in 0..size {
        sum += left_at::<P>(left, i).to_i64() + top_at::<P>(top, i as isize).to_i64();
    }
    let dc = ((sum + size as i64) >> (size.trailing_zeros() + 1)) as u64;
    let v = P::from_u64(dc);
    for y in 0..size {
        for x in 0..size {
            P::write(dst, dst_off(stride, x, y, P::BYTES), v);
        }
    }
}

pub fn intra_dc_left<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, left: &[u8]) {
    let mut sum = 0i64;
    for i in 0..size {
        sum += left_at::<P>(left, i).to_i64();
    }
    let dc = ((sum + size as i64 / 2) >> size.trailing_zeros()) as u64;
    let v = P::from_u64(dc);
    for y in 0..size {
        for x in 0..size {
            P::write(dst, dst_off(stride, x, y, P::BYTES), v);
        }
    }
}

pub fn intra_dc_top<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, top: &[u8]) {
    let mut sum = 0i64;
    for i in 0..size {
        sum += top_at::<P>(top, i as isize).to_i64();
    }
    let dc = ((sum + size as i64 / 2) >> size.trailing_zeros()) as u64;
    let v = P::from_u64(dc);
    for y in 0..size {
        for x in 0..size {
            P::write(dst, dst_off(stride, x, y, P::BYTES), v);
        }
    }
}

pub fn intra_dc_val<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, val: u8) {
    let v = P::from_u8(val);
    for y in 0..size {
        for x in 0..size {
            P::write(dst, dst_off(stride, x, y, P::BYTES), v);
        }
    }
}

// ---- diagonal down-left ----

pub fn intra_diag_downleft_4x4<P: Pixel>(dst: &mut [u8], stride: usize, top: &[u8]) {
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let (a0, a1, a2, a3, a4, a5, a6, a7) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6), t(7));
    let mut put = |x: usize, y: usize, v: i64| {
        let off = dst_off(stride, x, y, P::BYTES);
        P::write(dst, off, P::from_u64(v as u64));
    };
    put(0, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (a1 + a2 * 2 + a3 + 2) >> 2;
    put(1, 0, v);
    put(0, 1, v);
    let v = (a2 + a3 * 2 + a4 + 2) >> 2;
    put(2, 0, v);
    put(1, 1, v);
    put(0, 2, v);
    let v = (a3 + a4 * 2 + a5 + 2) >> 2;
    put(3, 0, v);
    put(2, 1, v);
    put(1, 2, v);
    put(0, 3, v);
    let v = (a4 + a5 * 2 + a6 + 2) >> 2;
    put(3, 1, v);
    put(2, 2, v);
    put(1, 3, v);
    let v = (a5 + a6 * 2 + a7 + 2) >> 2;
    put(3, 2, v);
    put(2, 3, v);
    put(3, 3, a7);
}

pub fn intra_diag_downleft<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, top: &[u8]) {
    if size == 4 {
        return intra_diag_downleft_4x4::<P>(dst, stride, top);
    }
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let mut v = vec![0i64; size - 1];
    for i in 0..size - 2 {
        v[i] = (t(i) + t(i + 1) * 2 + t(i + 2) + 2) >> 2;
    }
    v[size - 2] = (t(size - 2) + t(size - 1) * 3 + 2) >> 2;
    for j in 0..size {
        for i in 0..size - 1 - j {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, P::from_u64(v[j + i] as u64));
        }
        let fill = P::from_u64(t(size - 1) as u64);
        for i in size - 1 - j..size {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, fill);
        }
    }
}

// ---- diagonal down-right ----

pub fn intra_diag_downright_4x4<P: Pixel>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    let tl = top_at::<P>(top, -1).to_i64();
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let (a0, a1, a2, a3) = (t(0), t(1), t(2), t(3));
    let (l0, l1, l2, l3) = (l(3), l(2), l(1), l(0));
    let mut put = |x: usize, y: usize, v: i64| {
        let off = dst_off(stride, x, y, P::BYTES);
        P::write(dst, off, P::from_u64(v as u64));
    };
    put(0, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
    let v = (l0 + l1 * 2 + l2 + 2) >> 2;
    put(0, 2, v);
    put(1, 3, v);
    let v = (tl + l0 * 2 + l1 + 2) >> 2;
    put(0, 1, v);
    put(1, 2, v);
    put(2, 3, v);
    let v = (l0 + tl * 2 + a0 + 2) >> 2;
    put(0, 0, v);
    put(1, 1, v);
    put(2, 2, v);
    put(3, 3, v);
    let v = (tl + a0 * 2 + a1 + 2) >> 2;
    put(1, 0, v);
    put(2, 1, v);
    put(3, 2, v);
    let v = (a0 + a1 * 2 + a2 + 2) >> 2;
    put(2, 0, v);
    put(3, 1, v);
    put(3, 0, (a1 + a2 * 2 + a3 + 2) >> 2);
}

pub fn intra_diag_downright<P: Pixel>(
    size: usize,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    if size == 4 {
        return intra_diag_downright_4x4::<P>(dst, stride, left, top);
    }
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let mut v = vec![0i64; size + size - 1];
    for i in 0..size - 2 {
        v[i] = (l(i) + l(i + 1) * 2 + l(i + 2) + 2) >> 2;
        v[size + 1 + i] = (t(i) + t(i + 1) * 2 + t(i + 2) + 2) >> 2;
    }
    v[size - 2] = (l(size - 2) + l(size - 1) * 2 + top_at::<P>(top, -1).to_i64() + 2) >> 2;
    v[size - 1] = (l(size - 1) + top_at::<P>(top, -1).to_i64() * 2 + t(0) + 2) >> 2;
    v[size] = (top_at::<P>(top, -1).to_i64() + t(0) * 2 + t(1) + 2) >> 2;
    for j in 0..size {
        for i in 0..size {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, P::from_u64(v[size - 1 - j + i] as u64));
        }
    }
}

// ---- vertical right ----

pub fn intra_vert_right_4x4<P: Pixel>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    let tl = top_at::<P>(top, -1).to_i64();
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let (a0, a1, a2, a3) = (t(0), t(1), t(2), t(3));
    let (l0, l1, l2) = (l(3), l(2), l(1));
    let mut put = |x: usize, y: usize, v: i64| {
        let off = dst_off(stride, x, y, P::BYTES);
        P::write(dst, off, P::from_u64(v as u64));
    };
    put(0, 3, (l0 + l1 * 2 + l2 + 2) >> 2);
    put(0, 2, (tl + l0 * 2 + l1 + 2) >> 2);
    let v = (tl + a0 + 1) >> 1;
    put(0, 0, v);
    put(1, 2, v);
    let v = (l0 + tl * 2 + a0 + 2) >> 2;
    put(0, 1, v);
    put(1, 3, v);
    let v = (a0 + a1 + 1) >> 1;
    put(1, 0, v);
    put(2, 2, v);
    let v = (tl + a0 * 2 + a1 + 2) >> 2;
    put(1, 1, v);
    put(2, 3, v);
    let v = (a1 + a2 + 1) >> 1;
    put(2, 0, v);
    put(3, 2, v);
    let v = (a0 + a1 * 2 + a2 + 2) >> 2;
    put(2, 1, v);
    put(3, 3, v);
    put(3, 0, (a2 + a3 + 1) >> 1);
    put(3, 1, (a1 + a2 * 2 + a3 + 2) >> 2);
}

pub fn intra_vert_right<P: Pixel>(
    size: usize,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    if size == 4 {
        return intra_vert_right_4x4::<P>(dst, stride, left, top);
    }
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let n = size + size / 2 - 1;
    let mut ve = vec![0i64; n];
    let mut vo = vec![0i64; n];
    for i in 0..size / 2 - 2 {
        vo[i] = (l(i * 2 + 3) + l(i * 2 + 2) * 2 + l(i * 2 + 1) + 2) >> 2;
        ve[i] = (l(i * 2 + 4) + l(i * 2 + 3) * 2 + l(i * 2 + 2) + 2) >> 2;
    }
    vo[size / 2 - 2] = (l(size - 1) + l(size - 2) * 2 + l(size - 3) + 2) >> 2;
    ve[size / 2 - 2] = (top_at::<P>(top, -1).to_i64() + l(size - 1) * 2 + l(size - 2) + 2) >> 2;
    ve[size / 2 - 1] = (top_at::<P>(top, -1).to_i64() + t(0) + 1) >> 1;
    vo[size / 2 - 1] = (l(size - 1) + top_at::<P>(top, -1).to_i64() * 2 + t(0) + 2) >> 2;
    for i in 0..size - 1 {
        ve[size / 2 + i] = (t(i) + t(i + 1) + 1) >> 1;
        vo[size / 2 + i] = (top_at::<P>(top, i as isize - 1).to_i64() + t(i) * 2 + t(i + 1) + 2) >> 2;
    }
    for j in 0..size / 2 {
        for i in 0..size {
            let off = dst_off(stride, i, 2 * j, P::BYTES);
            P::write(dst, off, P::from_u64(ve[size / 2 - 1 - j + i] as u64));
            let off = dst_off(stride, i, 2 * j + 1, P::BYTES);
            P::write(dst, off, P::from_u64(vo[size / 2 - 1 - j + i] as u64));
        }
    }
}

// ---- horizontal down ----

pub fn intra_hor_down_4x4<P: Pixel>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    let tl = top_at::<P>(top, -1).to_i64();
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let (a0, a1, a2) = (t(0), t(1), t(2));
    let (l0, l1, l2, l3) = (l(3), l(2), l(1), l(0));
    let mut put = |x: usize, y: usize, v: i64| {
        let off = dst_off(stride, x, y, P::BYTES);
        P::write(dst, off, P::from_u64(v as u64));
    };
    put(2, 0, (tl + a0 * 2 + a1 + 2) >> 2);
    put(3, 0, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (tl + l0 + 1) >> 1;
    put(0, 0, v);
    put(2, 1, v);
    let v = (a0 + tl * 2 + l0 + 2) >> 2;
    put(1, 0, v);
    put(3, 1, v);
    let v = (l0 + l1 + 1) >> 1;
    put(0, 1, v);
    put(2, 2, v);
    let v = (tl + l0 * 2 + l1 + 2) >> 2;
    put(1, 1, v);
    put(3, 2, v);
    let v = (l1 + l2 + 1) >> 1;
    put(0, 2, v);
    put(2, 3, v);
    let v = (l0 + l1 * 2 + l2 + 2) >> 2;
    put(1, 2, v);
    put(3, 3, v);
    put(0, 3, (l2 + l3 + 1) >> 1);
    put(1, 3, (l1 + l2 * 2 + l3 + 2) >> 2);
}

pub fn intra_hor_down<P: Pixel>(
    size: usize,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
) {
    if size == 4 {
        return intra_hor_down_4x4::<P>(dst, stride, left, top);
    }
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let mut v = vec![0i64; size * 3 - 2];
    for i in 0..size - 2 {
        v[i * 2] = (l(i + 1) + l(i) + 1) >> 1;
        v[i * 2 + 1] = (l(i + 2) + l(i + 1) * 2 + l(i) + 2) >> 2;
        v[size * 2 + i] = (top_at::<P>(top, i as isize - 1).to_i64() + t(i) * 2 + t(i + 1) + 2) >> 2;
    }
    v[size * 2 - 2] = (top_at::<P>(top, -1).to_i64() + l(size - 1) + 1) >> 1;
    v[size * 2 - 4] = (l(size - 1) + l(size - 2) + 1) >> 1;
    v[size * 2 - 1] = (t(0) + top_at::<P>(top, -1).to_i64() * 2 + l(size - 1) + 2) >> 2;
    v[size * 2 - 3] = (top_at::<P>(top, -1).to_i64() + l(size - 1) * 2 + l(size - 2) + 2) >> 2;
    for j in 0..size {
        for i in 0..size {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, P::from_u64(v[size * 2 - 2 - j * 2 + i] as u64));
        }
    }
}

// ---- vertical left ----

pub fn intra_vert_left_4x4<P: Pixel>(dst: &mut [u8], stride: usize, top: &[u8]) {
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let (a0, a1, a2, a3, a4, a5, a6) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6));
    let mut put = |x: usize, y: usize, v: i64| {
        let off = dst_off(stride, x, y, P::BYTES);
        P::write(dst, off, P::from_u64(v as u64));
    };
    put(0, 0, (a0 + a1 + 1) >> 1);
    put(0, 1, (a0 + a1 * 2 + a2 + 2) >> 2);
    let v = (a1 + a2 + 1) >> 1;
    put(1, 0, v);
    put(0, 2, v);
    let v = (a1 + a2 * 2 + a3 + 2) >> 2;
    put(1, 1, v);
    put(0, 3, v);
    let v = (a2 + a3 + 1) >> 1;
    put(2, 0, v);
    put(1, 2, v);
    let v = (a2 + a3 * 2 + a4 + 2) >> 2;
    put(2, 1, v);
    put(1, 3, v);
    let v = (a3 + a4 + 1) >> 1;
    put(3, 0, v);
    put(2, 2, v);
    let v = (a3 + a4 * 2 + a5 + 2) >> 2;
    put(3, 1, v);
    put(2, 3, v);
    put(3, 2, (a4 + a5 + 1) >> 1);
    put(3, 3, (a4 + a5 * 2 + a6 + 2) >> 2);
}

pub fn intra_vert_left<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, top: &[u8]) {
    if size == 4 {
        return intra_vert_left_4x4::<P>(dst, stride, top);
    }
    let t = |i: usize| top_at::<P>(top, i as isize).to_i64();
    let mut ve = vec![0i64; size - 1];
    let mut vo = vec![0i64; size - 1];
    for i in 0..size - 2 {
        ve[i] = (t(i) + t(i + 1) + 1) >> 1;
        vo[i] = (t(i) + t(i + 1) * 2 + t(i + 2) + 2) >> 2;
    }
    ve[size - 2] = (t(size - 2) + t(size - 1) + 1) >> 1;
    vo[size - 2] = (t(size - 2) + t(size - 1) * 3 + 2) >> 2;
    for j in 0..size / 2 {
        for i in 0..size - j - 1 {
            let off = dst_off(stride, i, 2 * j, P::BYTES);
            P::write(dst, off, P::from_u64(ve[j + i] as u64));
            let off = dst_off(stride, i, 2 * j + 1, P::BYTES);
            P::write(dst, off, P::from_u64(vo[j + i] as u64));
        }
        let fill = P::from_u64(t(size - 1) as u64);
        for i in size - j - 1..size {
            let off = dst_off(stride, i, 2 * j, P::BYTES);
            P::write(dst, off, fill);
            let off = dst_off(stride, i, 2 * j + 1, P::BYTES);
            P::write(dst, off, fill);
        }
    }
}

// ---- horizontal up ----

pub fn intra_hor_up_4x4<P: Pixel>(dst: &mut [u8], stride: usize, left: &[u8]) {
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
    let mut put = |x: usize, y: usize, v: i64| {
        let off = dst_off(stride, x, y, P::BYTES);
        P::write(dst, off, P::from_u64(v as u64));
    };
    put(0, 0, (l0 + l1 + 1) >> 1);
    put(1, 0, (l0 + l1 * 2 + l2 + 2) >> 2);
    let v = (l1 + l2 + 1) >> 1;
    put(0, 1, v);
    put(2, 0, v);
    let v = (l1 + l2 * 2 + l3 + 2) >> 2;
    put(1, 1, v);
    put(3, 0, v);
    let v = (l2 + l3 + 1) >> 1;
    put(0, 2, v);
    put(2, 1, v);
    let v = (l2 + l3 * 3 + 2) >> 2;
    put(1, 2, v);
    put(3, 1, v);
    let v = l3;
    put(0, 3, v);
    put(1, 3, v);
    put(2, 2, v);
    put(2, 3, v);
    put(3, 2, v);
    put(3, 3, v);
}

pub fn intra_hor_up<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, left: &[u8]) {
    if size == 4 {
        return intra_hor_up_4x4::<P>(dst, stride, left);
    }
    let l = |i: usize| left_at::<P>(left, i).to_i64();
    let mut v = vec![0i64; size * 2 - 2];
    for i in 0..size - 2 {
        v[i * 2] = (l(i) + l(i + 1) + 1) >> 1;
        v[i * 2 + 1] = (l(i) + l(i + 1) * 2 + l(i + 2) + 2) >> 2;
    }
    v[size * 2 - 4] = (l(size - 2) + l(size - 1) + 1) >> 1;
    v[size * 2 - 3] = (l(size - 2) + l(size - 1) * 3 + 2) >> 2;
    for j in 0..size / 2 {
        for i in 0..size {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, P::from_u64(v[j * 2 + i] as u64));
        }
    }
    for j in size / 2..size {
        let n = size * 2 - 2 - j * 2;
        for i in 0..n {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, P::from_u64(v[j * 2 + i] as u64));
        }
        let fill = P::from_u64(l(size - 1) as u64);
        for i in n..size {
            let off = dst_off(stride, i, j, P::BYTES);
            P::write(dst, off, fill);
        }
    }
}

/// `av_clip_pixel()` fill of a whole block with an arbitrary pixel value
/// (the C `dc_128/127/129` kernels use `128 << (BIT_DEPTH - 8)`).
pub fn intra_dc_fill<P: Pixel>(size: usize, dst: &mut [u8], stride: usize, val: P) {
    for y in 0..size {
        for x in 0..size {
            P::write(dst, dst_off(stride, x, y, P::BYTES), val);
        }
    }
}

// ============================================================================
// Inverse transforms (vp9dsp_template.c)
//
// The 1-D kernels are generic over `P::DctInt` (i32 for 8-bit, i64 for
// 10/12-bit) so the C wrapping semantics are reproduced exactly.
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TxfmKind {
    Dct,
    Adst,
    Wht,
}

fn idct4_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0 = i(0)
        .wrapping_add(i(2))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t1 = i(0)
        .wrapping_sub(i(2))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t2 = i(1)
        .wrapping_mul(c(6270))
        .wrapping_sub(i(3).wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t3 = i(1)
        .wrapping_mul(c(15137))
        .wrapping_add(i(3).wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    out[0] = P::coef_trunc(t0.wrapping_add(t3).to_i64());
    out[1] = P::coef_trunc(t1.wrapping_add(t2).to_i64());
    out[2] = P::coef_trunc(t1.wrapping_sub(t2).to_i64());
    out[3] = P::coef_trunc(t0.wrapping_sub(t3).to_i64());
}

fn iadst4_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0 = c(5283)
        .wrapping_mul(i(0))
        .wrapping_add(c(15212).wrapping_mul(i(2)))
        .wrapping_add(c(9929).wrapping_mul(i(3)));
    let t1 = c(9929)
        .wrapping_mul(i(0))
        .wrapping_sub(c(5283).wrapping_mul(i(2)))
        .wrapping_sub(c(15212).wrapping_mul(i(3)));
    let t2 = c(13377).wrapping_mul(i(0).wrapping_sub(i(2)).wrapping_add(i(3)));
    let t3 = c(13377).wrapping_mul(i(1));
    out[0] = P::coef_trunc(t0.wrapping_add(t3).wrapping_add(c(1 << 13)).shr(14).to_i64());
    out[1] = P::coef_trunc(t1.wrapping_add(t3).wrapping_add(c(1 << 13)).shr(14).to_i64());
    out[2] = P::coef_trunc(t2.wrapping_add(c(1 << 13)).shr(14).to_i64());
    out[3] = P::coef_trunc(
        t0.wrapping_add(t1)
            .wrapping_sub(t3)
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
}

fn idct8_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0a = i(0)
        .wrapping_add(i(4))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t1a = i(0)
        .wrapping_sub(i(4))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t2a = i(2)
        .wrapping_mul(c(6270))
        .wrapping_sub(i(6).wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t3a = i(2)
        .wrapping_mul(c(15137))
        .wrapping_add(i(6).wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t4a = i(1)
        .wrapping_mul(c(3196))
        .wrapping_sub(i(7).wrapping_mul(c(16069)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t5a = i(5)
        .wrapping_mul(c(13623))
        .wrapping_sub(i(3).wrapping_mul(c(9102)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t6a = i(5)
        .wrapping_mul(c(9102))
        .wrapping_add(i(3).wrapping_mul(c(13623)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t7a = i(1)
        .wrapping_mul(c(16069))
        .wrapping_add(i(7).wrapping_mul(c(3196)))
        .wrapping_add(c(1 << 13))
        .shr(14);

    let t0 = t0a.wrapping_add(t3a);
    let t1 = t1a.wrapping_add(t2a);
    let t2 = t1a.wrapping_sub(t2a);
    let t3 = t0a.wrapping_sub(t3a);
    let t4 = t4a.wrapping_add(t5a);
    let t5a = t4a.wrapping_sub(t5a);
    let t7 = t7a.wrapping_add(t6a);
    let t6a = t7a.wrapping_sub(t6a);

    let t5 = t6a.wrapping_sub(t5a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);
    let t6 = t6a.wrapping_add(t5a).wrapping_mul(c(11585)).wrapping_add(c(1 << 13)).shr(14);

    out[0] = P::coef_trunc(t0.wrapping_add(t7).to_i64());
    out[1] = P::coef_trunc(t1.wrapping_add(t6).to_i64());
    out[2] = P::coef_trunc(t2.wrapping_add(t5).to_i64());
    out[3] = P::coef_trunc(t3.wrapping_add(t4).to_i64());
    out[4] = P::coef_trunc(t3.wrapping_sub(t4).to_i64());
    out[5] = P::coef_trunc(t2.wrapping_sub(t5).to_i64());
    out[6] = P::coef_trunc(t1.wrapping_sub(t6).to_i64());
    out[7] = P::coef_trunc(t0.wrapping_sub(t7).to_i64());
}

fn iadst8_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0a = c(16305).wrapping_mul(i(7)).wrapping_add(c(1606).wrapping_mul(i(0)));
    let t1a = c(1606).wrapping_mul(i(7)).wrapping_sub(c(16305).wrapping_mul(i(0)));
    let t2a = c(14449).wrapping_mul(i(5)).wrapping_add(c(7723).wrapping_mul(i(2)));
    let t3a = c(7723).wrapping_mul(i(5)).wrapping_sub(c(14449).wrapping_mul(i(2)));
    let t4a = c(10394).wrapping_mul(i(3)).wrapping_add(c(12665).wrapping_mul(i(4)));
    let t5a = c(12665).wrapping_mul(i(3)).wrapping_sub(c(10394).wrapping_mul(i(4)));
    let t6a = c(4756).wrapping_mul(i(1)).wrapping_add(c(15679).wrapping_mul(i(6)));
    let t7a = c(15679).wrapping_mul(i(1)).wrapping_sub(c(4756).wrapping_mul(i(6)));

    let t0 = t0a.wrapping_add(t4a).wrapping_add(c(1 << 13)).shr(14);
    let t1 = t1a.wrapping_add(t5a).wrapping_add(c(1 << 13)).shr(14);
    let t2 = t2a.wrapping_add(t6a).wrapping_add(c(1 << 13)).shr(14);
    let t3 = t3a.wrapping_add(t7a).wrapping_add(c(1 << 13)).shr(14);
    let t4 = t0a.wrapping_sub(t4a).wrapping_add(c(1 << 13)).shr(14);
    let t5 = t1a.wrapping_sub(t5a).wrapping_add(c(1 << 13)).shr(14);
    let t6 = t2a.wrapping_sub(t6a).wrapping_add(c(1 << 13)).shr(14);
    let t7 = t3a.wrapping_sub(t7a).wrapping_add(c(1 << 13)).shr(14);

    let t4a = c(15137).wrapping_mul(t4).wrapping_add(c(6270).wrapping_mul(t5));
    let t5a = c(6270).wrapping_mul(t4).wrapping_sub(c(15137).wrapping_mul(t5));
    let t6a = c(15137).wrapping_mul(t7).wrapping_sub(c(6270).wrapping_mul(t6));
    let t7a = c(6270).wrapping_mul(t7).wrapping_add(c(15137).wrapping_mul(t6));

    out[0] = P::coef_trunc(t0.wrapping_add(t2).to_i64());
    out[7] = P::coef_trunc(t1.wrapping_add(t3).wrapping_neg().to_i64());
    let t2 = t0.wrapping_sub(t2);
    let t3 = t1.wrapping_sub(t3);

    out[1] = P::coef_trunc(
        c(1 << 13)
            .wrapping_add(t4a)
            .wrapping_add(t6a)
            .shr(14)
            .wrapping_neg()
            .to_i64(),
    );
    out[6] = P::coef_trunc(
        c(1 << 13)
            .wrapping_add(t5a)
            .wrapping_add(t7a)
            .shr(14)
            .to_i64(),
    );
    let t6 = c(1 << 13)
        .wrapping_add(t4a)
        .wrapping_sub(t6a)
        .shr(14);
    let t7 = c(1 << 13)
        .wrapping_add(t5a)
        .wrapping_sub(t7a)
        .shr(14);

    out[3] = P::coef_trunc(
        t2.wrapping_add(t3)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .wrapping_neg()
            .to_i64(),
    );
    out[4] = P::coef_trunc(
        t2.wrapping_sub(t3)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[2] = P::coef_trunc(
        t6.wrapping_add(t7)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[5] = P::coef_trunc(
        t6.wrapping_sub(t7)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .wrapping_neg()
            .to_i64(),
    );
}

fn idct16_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0a = i(0)
        .wrapping_add(i(8))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t1a = i(0)
        .wrapping_sub(i(8))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t2a = i(4)
        .wrapping_mul(c(6270))
        .wrapping_sub(i(12).wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t3a = i(4)
        .wrapping_mul(c(15137))
        .wrapping_add(i(12).wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t4a = i(2)
        .wrapping_mul(c(3196))
        .wrapping_sub(i(14).wrapping_mul(c(16069)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t7a = i(2)
        .wrapping_mul(c(16069))
        .wrapping_add(i(14).wrapping_mul(c(3196)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t5a = i(10)
        .wrapping_mul(c(13623))
        .wrapping_sub(i(6).wrapping_mul(c(9102)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t6a = i(10)
        .wrapping_mul(c(9102))
        .wrapping_add(i(6).wrapping_mul(c(13623)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t8a = i(1)
        .wrapping_mul(c(1606))
        .wrapping_sub(i(15).wrapping_mul(c(16305)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t15a = i(1)
        .wrapping_mul(c(16305))
        .wrapping_add(i(15).wrapping_mul(c(1606)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t9a = i(9)
        .wrapping_mul(c(12665))
        .wrapping_sub(i(7).wrapping_mul(c(10394)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t14a = i(9)
        .wrapping_mul(c(10394))
        .wrapping_add(i(7).wrapping_mul(c(12665)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t10a = i(5)
        .wrapping_mul(c(7723))
        .wrapping_sub(i(11).wrapping_mul(c(14449)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t13a = i(5)
        .wrapping_mul(c(14449))
        .wrapping_add(i(11).wrapping_mul(c(7723)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t11a = i(13)
        .wrapping_mul(c(15679))
        .wrapping_sub(i(3).wrapping_mul(c(4756)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t12a = i(13)
        .wrapping_mul(c(4756))
        .wrapping_add(i(3).wrapping_mul(c(15679)))
        .wrapping_add(c(1 << 13))
        .shr(14);

    let t0 = t0a.wrapping_add(t3a);
    let t1 = t1a.wrapping_add(t2a);
    let t2 = t1a.wrapping_sub(t2a);
    let t3 = t0a.wrapping_sub(t3a);
    let t4 = t4a.wrapping_add(t5a);
    let t5 = t4a.wrapping_sub(t5a);
    let t6 = t7a.wrapping_sub(t6a);
    let t7 = t7a.wrapping_add(t6a);
    let t8 = t8a.wrapping_add(t9a);
    let t9 = t8a.wrapping_sub(t9a);
    let t10 = t11a.wrapping_sub(t10a);
    let t11 = t11a.wrapping_add(t10a);
    let t12 = t12a.wrapping_add(t13a);
    let t13 = t12a.wrapping_sub(t13a);
    let t14 = t15a.wrapping_sub(t14a);
    let t15 = t15a.wrapping_add(t14a);

    let t5a = t6
        .wrapping_sub(t5)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t6a = t6
        .wrapping_add(t5)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t9a = t14
        .wrapping_mul(c(6270))
        .wrapping_sub(t9.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t14a = t14
        .wrapping_mul(c(15137))
        .wrapping_add(t9.wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t10a = t13
        .wrapping_mul(c(15137))
        .wrapping_add(t10.wrapping_mul(c(6270)))
        .wrapping_neg()
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t13a = t13
        .wrapping_mul(c(6270))
        .wrapping_sub(t10.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);

    let t0a = t0.wrapping_add(t7);
    let t1a = t1.wrapping_add(t6a);
    let t2a = t2.wrapping_add(t5a);
    let t3a = t3.wrapping_add(t4);
    let t4 = t3.wrapping_sub(t4);
    let t5 = t2.wrapping_sub(t5a);
    let t6 = t1.wrapping_sub(t6a);
    let t7 = t0.wrapping_sub(t7);
    let t8a = t8.wrapping_add(t11);
    let t9 = t9a.wrapping_add(t10a);
    let t10 = t9a.wrapping_sub(t10a);
    let t11a = t8.wrapping_sub(t11);
    let t12a = t15.wrapping_sub(t12);
    let t13 = t14a.wrapping_sub(t13a);
    let t14 = t14a.wrapping_add(t13a);
    let t15a = t15.wrapping_add(t12);

    let t10a = t13
        .wrapping_sub(t10)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t13a = t13
        .wrapping_add(t10)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t11 = t12a
        .wrapping_sub(t11a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t12 = t12a
        .wrapping_add(t11a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);

    out[0] = P::coef_trunc(t0a.wrapping_add(t15a).to_i64());
    out[1] = P::coef_trunc(t1a.wrapping_add(t14).to_i64());
    out[2] = P::coef_trunc(t2a.wrapping_add(t13a).to_i64());
    out[3] = P::coef_trunc(t3a.wrapping_add(t12).to_i64());
    out[4] = P::coef_trunc(t4.wrapping_add(t11).to_i64());
    out[5] = P::coef_trunc(t5.wrapping_add(t10a).to_i64());
    out[6] = P::coef_trunc(t6.wrapping_add(t9).to_i64());
    out[7] = P::coef_trunc(t7.wrapping_add(t8a).to_i64());
    out[8] = P::coef_trunc(t7.wrapping_sub(t8a).to_i64());
    out[9] = P::coef_trunc(t6.wrapping_sub(t9).to_i64());
    out[10] = P::coef_trunc(t5.wrapping_sub(t10a).to_i64());
    out[11] = P::coef_trunc(t4.wrapping_sub(t11).to_i64());
    out[12] = P::coef_trunc(t3a.wrapping_sub(t12).to_i64());
    out[13] = P::coef_trunc(t2a.wrapping_sub(t13a).to_i64());
    out[14] = P::coef_trunc(t1a.wrapping_sub(t14).to_i64());
    out[15] = P::coef_trunc(t0a.wrapping_sub(t15a).to_i64());
}

fn iadst16_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0 = c(16364).wrapping_mul(i(15)).wrapping_add(c(804).wrapping_mul(i(0)));
    let t1 = c(804).wrapping_mul(i(15)).wrapping_sub(c(16364).wrapping_mul(i(0)));
    let t2 = c(15893).wrapping_mul(i(13)).wrapping_add(c(3981).wrapping_mul(i(2)));
    let t3 = c(3981).wrapping_mul(i(13)).wrapping_sub(c(15893).wrapping_mul(i(2)));
    let t4 = c(14811).wrapping_mul(i(11)).wrapping_add(c(7005).wrapping_mul(i(4)));
    let t5 = c(7005).wrapping_mul(i(11)).wrapping_sub(c(14811).wrapping_mul(i(4)));
    let t6 = c(13160).wrapping_mul(i(9)).wrapping_add(c(9760).wrapping_mul(i(6)));
    let t7 = c(9760).wrapping_mul(i(9)).wrapping_sub(c(13160).wrapping_mul(i(6)));
    let t8 = c(11003).wrapping_mul(i(7)).wrapping_add(c(12140).wrapping_mul(i(8)));
    let t9 = c(12140).wrapping_mul(i(7)).wrapping_sub(c(11003).wrapping_mul(i(8)));
    let t10 = c(8423).wrapping_mul(i(5)).wrapping_add(c(14053).wrapping_mul(i(10)));
    let t11 = c(14053).wrapping_mul(i(5)).wrapping_sub(c(8423).wrapping_mul(i(10)));
    let t12 = c(5520).wrapping_mul(i(3)).wrapping_add(c(15426).wrapping_mul(i(12)));
    let t13 = c(15426).wrapping_mul(i(3)).wrapping_sub(c(5520).wrapping_mul(i(12)));
    let t14 = c(2404).wrapping_mul(i(1)).wrapping_add(c(16207).wrapping_mul(i(14)));
    let t15 = c(16207).wrapping_mul(i(1)).wrapping_sub(c(2404).wrapping_mul(i(14)));

    let t0a = c(1 << 13).wrapping_add(t0).wrapping_add(t8).shr(14);
    let t1a = c(1 << 13).wrapping_add(t1).wrapping_add(t9).shr(14);
    let t2a = c(1 << 13).wrapping_add(t2).wrapping_add(t10).shr(14);
    let t3a = c(1 << 13).wrapping_add(t3).wrapping_add(t11).shr(14);
    let t4a = c(1 << 13).wrapping_add(t4).wrapping_add(t12).shr(14);
    let t5a = c(1 << 13).wrapping_add(t5).wrapping_add(t13).shr(14);
    let t6a = c(1 << 13).wrapping_add(t6).wrapping_add(t14).shr(14);
    let t7a = c(1 << 13).wrapping_add(t7).wrapping_add(t15).shr(14);
    let t8a = c(1 << 13).wrapping_add(t0).wrapping_sub(t8).shr(14);
    let t9a = c(1 << 13).wrapping_add(t1).wrapping_sub(t9).shr(14);
    let t10a = c(1 << 13).wrapping_add(t2).wrapping_sub(t10).shr(14);
    let t11a = c(1 << 13).wrapping_add(t3).wrapping_sub(t11).shr(14);
    let t12a = c(1 << 13).wrapping_add(t4).wrapping_sub(t12).shr(14);
    let t13a = c(1 << 13).wrapping_add(t5).wrapping_sub(t13).shr(14);
    let t14a = c(1 << 13).wrapping_add(t6).wrapping_sub(t14).shr(14);
    let t15a = c(1 << 13).wrapping_add(t7).wrapping_sub(t15).shr(14);

    let t8 = t8a.wrapping_mul(c(16069)).wrapping_add(t9a.wrapping_mul(c(3196)));
    let t9 = t8a.wrapping_mul(c(3196)).wrapping_sub(t9a.wrapping_mul(c(16069)));
    let t10 = t10a.wrapping_mul(c(9102)).wrapping_add(t11a.wrapping_mul(c(13623)));
    let t11 = t10a.wrapping_mul(c(13623)).wrapping_sub(t11a.wrapping_mul(c(9102)));
    let t12 = t13a.wrapping_mul(c(16069)).wrapping_sub(t12a.wrapping_mul(c(3196)));
    let t13 = t13a.wrapping_mul(c(3196)).wrapping_add(t12a.wrapping_mul(c(16069)));
    let t14 = t15a.wrapping_mul(c(9102)).wrapping_sub(t14a.wrapping_mul(c(13623)));
    let t15 = t15a.wrapping_mul(c(13623)).wrapping_add(t14a.wrapping_mul(c(9102)));

    let t0 = t0a.wrapping_add(t4a);
    let t1 = t1a.wrapping_add(t5a);
    let t2 = t2a.wrapping_add(t6a);
    let t3 = t3a.wrapping_add(t7a);
    let t4 = t0a.wrapping_sub(t4a);
    let t5 = t1a.wrapping_sub(t5a);
    let t6 = t2a.wrapping_sub(t6a);
    let t7 = t3a.wrapping_sub(t7a);
    let t8a = c(1 << 13).wrapping_add(t8).wrapping_add(t12).shr(14);
    let t9a = c(1 << 13).wrapping_add(t9).wrapping_add(t13).shr(14);
    let t10a = c(1 << 13).wrapping_add(t10).wrapping_add(t14).shr(14);
    let t11a = c(1 << 13).wrapping_add(t11).wrapping_add(t15).shr(14);
    let t12a = c(1 << 13).wrapping_add(t8).wrapping_sub(t12).shr(14);
    let t13a = c(1 << 13).wrapping_add(t9).wrapping_sub(t13).shr(14);
    let t14a = c(1 << 13).wrapping_add(t10).wrapping_sub(t14).shr(14);
    let t15a = c(1 << 13).wrapping_add(t11).wrapping_sub(t15).shr(14);

    let t4a = t4.wrapping_mul(c(15137)).wrapping_add(t5.wrapping_mul(c(6270)));
    let t5a = t4.wrapping_mul(c(6270)).wrapping_sub(t5.wrapping_mul(c(15137)));
    let t6a = t7.wrapping_mul(c(15137)).wrapping_sub(t6.wrapping_mul(c(6270)));
    let t7a = t7.wrapping_mul(c(6270)).wrapping_add(t6.wrapping_mul(c(15137)));
    let t12 = t12a.wrapping_mul(c(15137)).wrapping_add(t13a.wrapping_mul(c(6270)));
    let t13 = t12a.wrapping_mul(c(6270)).wrapping_sub(t13a.wrapping_mul(c(15137)));
    let t14 = t15a.wrapping_mul(c(15137)).wrapping_sub(t14a.wrapping_mul(c(6270)));
    let t15 = t15a.wrapping_mul(c(6270)).wrapping_add(t14a.wrapping_mul(c(15137)));

    out[0] = P::coef_trunc(t0.wrapping_add(t2).to_i64());
    out[15] = P::coef_trunc(t1.wrapping_add(t3).wrapping_neg().to_i64());
    let t2a = t0.wrapping_sub(t2);
    let t3a = t1.wrapping_sub(t3);
    out[3] = P::coef_trunc(
        c(1 << 13)
            .wrapping_add(t4a)
            .wrapping_add(t6a)
            .shr(14)
            .wrapping_neg()
            .to_i64(),
    );
    out[12] = P::coef_trunc(
        c(1 << 13)
            .wrapping_add(t5a)
            .wrapping_add(t7a)
            .shr(14)
            .to_i64(),
    );
    let t6 = c(1 << 13)
        .wrapping_add(t4a)
        .wrapping_sub(t6a)
        .shr(14);
    let t7 = c(1 << 13)
        .wrapping_add(t5a)
        .wrapping_sub(t7a)
        .shr(14);
    out[1] = P::coef_trunc(t8a.wrapping_add(t10a).wrapping_neg().to_i64());
    out[14] = P::coef_trunc(t9a.wrapping_add(t11a).to_i64());
    let t10 = t8a.wrapping_sub(t10a);
    let t11 = t9a.wrapping_sub(t11a);
    out[2] = P::coef_trunc(
        c(1 << 13)
            .wrapping_add(t12)
            .wrapping_add(t14)
            .shr(14)
            .to_i64(),
    );
    out[13] = P::coef_trunc(
        c(1 << 13)
            .wrapping_add(t13)
            .wrapping_add(t15)
            .shr(14)
            .wrapping_neg()
            .to_i64(),
    );
    let t14a = c(1 << 13)
        .wrapping_add(t12)
        .wrapping_sub(t14)
        .shr(14);
    let t15a = c(1 << 13)
        .wrapping_add(t13)
        .wrapping_sub(t15)
        .shr(14);

    out[7] = P::coef_trunc(
        t2a
            .wrapping_add(t3a)
            .wrapping_neg()
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[8] = P::coef_trunc(
        t2a
            .wrapping_sub(t3a)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[4] = P::coef_trunc(
        t7.wrapping_add(t6)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[11] = P::coef_trunc(
        t7.wrapping_sub(t6)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[6] = P::coef_trunc(
        t11
            .wrapping_add(t10)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[9] = P::coef_trunc(
        t11
            .wrapping_sub(t10)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[5] = P::coef_trunc(
        t14a
            .wrapping_add(t15a)
            .wrapping_neg()
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
    out[10] = P::coef_trunc(
        t14a
            .wrapping_sub(t15a)
            .wrapping_mul(c(11585))
            .wrapping_add(c(1 << 13))
            .shr(14)
            .to_i64(),
    );
}

fn idct32_1d<P: Pixel>(inp: &[i64], out: &mut [i64]) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let c = P::DctInt::from_i32;
    let t0a = i(0)
        .wrapping_add(i(16))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t1a = i(0)
        .wrapping_sub(i(16))
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t2a = i(8)
        .wrapping_mul(c(6270))
        .wrapping_sub(i(24).wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t3a = i(8)
        .wrapping_mul(c(15137))
        .wrapping_add(i(24).wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t4a = i(4)
        .wrapping_mul(c(3196))
        .wrapping_sub(i(28).wrapping_mul(c(16069)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t7a = i(4)
        .wrapping_mul(c(16069))
        .wrapping_add(i(28).wrapping_mul(c(3196)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t5a = i(20)
        .wrapping_mul(c(13623))
        .wrapping_sub(i(12).wrapping_mul(c(9102)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t6a = i(20)
        .wrapping_mul(c(9102))
        .wrapping_add(i(12).wrapping_mul(c(13623)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t8a = i(2)
        .wrapping_mul(c(1606))
        .wrapping_sub(i(30).wrapping_mul(c(16305)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t15a = i(2)
        .wrapping_mul(c(16305))
        .wrapping_add(i(30).wrapping_mul(c(1606)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t9a = i(18)
        .wrapping_mul(c(12665))
        .wrapping_sub(i(14).wrapping_mul(c(10394)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t14a = i(18)
        .wrapping_mul(c(10394))
        .wrapping_add(i(14).wrapping_mul(c(12665)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t10a = i(10)
        .wrapping_mul(c(7723))
        .wrapping_sub(i(22).wrapping_mul(c(14449)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t13a = i(10)
        .wrapping_mul(c(14449))
        .wrapping_add(i(22).wrapping_mul(c(7723)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t11a = i(26)
        .wrapping_mul(c(15679))
        .wrapping_sub(i(6).wrapping_mul(c(4756)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t12a = i(26)
        .wrapping_mul(c(4756))
        .wrapping_add(i(6).wrapping_mul(c(15679)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t16a = i(1)
        .wrapping_mul(c(804))
        .wrapping_sub(i(31).wrapping_mul(c(16364)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t31a = i(1)
        .wrapping_mul(c(16364))
        .wrapping_add(i(31).wrapping_mul(c(804)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t17a = i(17)
        .wrapping_mul(c(12140))
        .wrapping_sub(i(15).wrapping_mul(c(11003)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t30a = i(17)
        .wrapping_mul(c(11003))
        .wrapping_add(i(15).wrapping_mul(c(12140)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t18a = i(9)
        .wrapping_mul(c(7005))
        .wrapping_sub(i(23).wrapping_mul(c(14811)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t29a = i(9)
        .wrapping_mul(c(14811))
        .wrapping_add(i(23).wrapping_mul(c(7005)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t19a = i(25)
        .wrapping_mul(c(15426))
        .wrapping_sub(i(7).wrapping_mul(c(5520)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t28a = i(25)
        .wrapping_mul(c(5520))
        .wrapping_add(i(7).wrapping_mul(c(15426)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t20a = i(5)
        .wrapping_mul(c(3981))
        .wrapping_sub(i(27).wrapping_mul(c(15893)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t27a = i(5)
        .wrapping_mul(c(15893))
        .wrapping_add(i(27).wrapping_mul(c(3981)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t21a = i(21)
        .wrapping_mul(c(14053))
        .wrapping_sub(i(11).wrapping_mul(c(8423)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t26a = i(21)
        .wrapping_mul(c(8423))
        .wrapping_add(i(11).wrapping_mul(c(14053)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t22a = i(13)
        .wrapping_mul(c(9760))
        .wrapping_sub(i(19).wrapping_mul(c(13160)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t25a = i(13)
        .wrapping_mul(c(13160))
        .wrapping_add(i(19).wrapping_mul(c(9760)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t23a = i(29)
        .wrapping_mul(c(16207))
        .wrapping_sub(i(3).wrapping_mul(c(2404)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t24a = i(29)
        .wrapping_mul(c(2404))
        .wrapping_add(i(3).wrapping_mul(c(16207)))
        .wrapping_add(c(1 << 13))
        .shr(14);

    let t0 = t0a.wrapping_add(t3a);
    let t1 = t1a.wrapping_add(t2a);
    let t2 = t1a.wrapping_sub(t2a);
    let t3 = t0a.wrapping_sub(t3a);
    let t4 = t4a.wrapping_add(t5a);
    let t5 = t4a.wrapping_sub(t5a);
    let t6 = t7a.wrapping_sub(t6a);
    let t7 = t7a.wrapping_add(t6a);
    let t8 = t8a.wrapping_add(t9a);
    let t9 = t8a.wrapping_sub(t9a);
    let t10 = t11a.wrapping_sub(t10a);
    let t11 = t11a.wrapping_add(t10a);
    let t12 = t12a.wrapping_add(t13a);
    let t13 = t12a.wrapping_sub(t13a);
    let t14 = t15a.wrapping_sub(t14a);
    let t15 = t15a.wrapping_add(t14a);
    let t16 = t16a.wrapping_add(t17a);
    let t17 = t16a.wrapping_sub(t17a);
    let t18 = t19a.wrapping_sub(t18a);
    let t19 = t19a.wrapping_add(t18a);
    let t20 = t20a.wrapping_add(t21a);
    let t21 = t20a.wrapping_sub(t21a);
    let t22 = t23a.wrapping_sub(t22a);
    let t23 = t23a.wrapping_add(t22a);
    let t24 = t24a.wrapping_add(t25a);
    let t25 = t24a.wrapping_sub(t25a);
    let t26 = t27a.wrapping_sub(t26a);
    let t27 = t27a.wrapping_add(t26a);
    let t28 = t28a.wrapping_add(t29a);
    let t29 = t28a.wrapping_sub(t29a);
    let t30 = t31a.wrapping_sub(t30a);
    let t31 = t31a.wrapping_add(t30a);

    let t5a = t6
        .wrapping_sub(t5)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t6a = t6
        .wrapping_add(t5)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t9a = t14
        .wrapping_mul(c(6270))
        .wrapping_sub(t9.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t14a = t14
        .wrapping_mul(c(15137))
        .wrapping_add(t9.wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t10a = t13
        .wrapping_mul(c(15137))
        .wrapping_add(t10.wrapping_mul(c(6270)))
        .wrapping_neg()
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t13a = t13
        .wrapping_mul(c(6270))
        .wrapping_sub(t10.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t17a = t30
        .wrapping_mul(c(3196))
        .wrapping_sub(t17.wrapping_mul(c(16069)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t30a = t30
        .wrapping_mul(c(16069))
        .wrapping_add(t17.wrapping_mul(c(3196)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t18a = t29
        .wrapping_mul(c(16069))
        .wrapping_add(t18.wrapping_mul(c(3196)))
        .wrapping_neg()
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t29a = t29
        .wrapping_mul(c(3196))
        .wrapping_sub(t18.wrapping_mul(c(16069)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t21a = t26
        .wrapping_mul(c(13623))
        .wrapping_sub(t21.wrapping_mul(c(9102)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t26a = t26
        .wrapping_mul(c(9102))
        .wrapping_add(t21.wrapping_mul(c(13623)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t22a = t25
        .wrapping_mul(c(9102))
        .wrapping_add(t22.wrapping_mul(c(13623)))
        .wrapping_neg()
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t25a = t25
        .wrapping_mul(c(13623))
        .wrapping_sub(t22.wrapping_mul(c(9102)))
        .wrapping_add(c(1 << 13))
        .shr(14);

    let t0a = t0.wrapping_add(t7);
    let t1a = t1.wrapping_add(t6a);
    let t2a = t2.wrapping_add(t5a);
    let t3a = t3.wrapping_add(t4);
    let t4a = t3.wrapping_sub(t4);
    let t5 = t2.wrapping_sub(t5a);
    let t6 = t1.wrapping_sub(t6a);
    let t7a = t0.wrapping_sub(t7);
    let t8a = t8.wrapping_add(t11);
    let t9 = t9a.wrapping_add(t10a);
    let t10 = t9a.wrapping_sub(t10a);
    let t11a = t8.wrapping_sub(t11);
    let t12a = t15.wrapping_sub(t12);
    let t13 = t14a.wrapping_sub(t13a);
    let t14 = t14a.wrapping_add(t13a);
    let t15a = t15.wrapping_add(t12);
    let t16a = t16.wrapping_add(t19);
    let t17 = t17a.wrapping_add(t18a);
    let t18 = t17a.wrapping_sub(t18a);
    let t19a = t16.wrapping_sub(t19);
    let t20a = t23.wrapping_sub(t20);
    let t21 = t22a.wrapping_sub(t21a);
    let t22 = t22a.wrapping_add(t21a);
    let t23a = t23.wrapping_add(t20);
    let t24a = t24.wrapping_add(t27);
    let t25 = t25a.wrapping_add(t26a);
    let t26 = t25a.wrapping_sub(t26a);
    let t27a = t24.wrapping_sub(t27);
    let t28a = t31.wrapping_sub(t28);
    let t29 = t30a.wrapping_sub(t29a);
    let t30 = t30a.wrapping_add(t29a);
    let t31a = t31.wrapping_add(t28);

    let t10a = t13
        .wrapping_sub(t10)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t13a = t13
        .wrapping_add(t10)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t11 = t12a
        .wrapping_sub(t11a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t12 = t12a
        .wrapping_add(t11a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t18a = t29
        .wrapping_mul(c(6270))
        .wrapping_sub(t18.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t29a = t29
        .wrapping_mul(c(15137))
        .wrapping_add(t18.wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t19 = t28a
        .wrapping_mul(c(6270))
        .wrapping_sub(t19a.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t28 = t28a
        .wrapping_mul(c(15137))
        .wrapping_add(t19a.wrapping_mul(c(6270)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t20 = t27a
        .wrapping_mul(c(15137))
        .wrapping_add(t20a.wrapping_mul(c(6270)))
        .wrapping_neg()
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t27 = t27a
        .wrapping_mul(c(6270))
        .wrapping_sub(t20a.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t21a = t26
        .wrapping_mul(c(15137))
        .wrapping_add(t21.wrapping_mul(c(6270)))
        .wrapping_neg()
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t26a = t26
        .wrapping_mul(c(6270))
        .wrapping_sub(t21.wrapping_mul(c(15137)))
        .wrapping_add(c(1 << 13))
        .shr(14);

    let t0 = t0a.wrapping_add(t15a);
    let t1 = t1a.wrapping_add(t14);
    let t2 = t2a.wrapping_add(t13a);
    let t3 = t3a.wrapping_add(t12);
    let t4 = t4a.wrapping_add(t11);
    let t5a = t5.wrapping_add(t10a);
    let t6a = t6.wrapping_add(t9);
    let t7 = t7a.wrapping_add(t8a);
    let t8 = t7a.wrapping_sub(t8a);
    let t9a = t6.wrapping_sub(t9);
    let t10 = t5.wrapping_sub(t10a);
    let t11a = t4a.wrapping_sub(t11);
    let t12a = t3a.wrapping_sub(t12);
    let t13 = t2a.wrapping_sub(t13a);
    let t14a = t1a.wrapping_sub(t14);
    let t15 = t0a.wrapping_sub(t15a);
    let t16 = t16a.wrapping_add(t23a);
    let t17a = t17.wrapping_add(t22);
    let t18 = t18a.wrapping_add(t21a);
    let t19a = t19.wrapping_add(t20);
    let t20a = t19.wrapping_sub(t20);
    let t21 = t18a.wrapping_sub(t21a);
    let t22a = t17.wrapping_sub(t22);
    let t23 = t16a.wrapping_sub(t23a);
    let t24 = t31a.wrapping_sub(t24a);
    let t25a = t30.wrapping_sub(t25);
    let t26 = t29a.wrapping_sub(t26a);
    let t27a = t28.wrapping_sub(t27);
    let t28a = t28.wrapping_add(t27);
    let t29 = t29a.wrapping_add(t26a);
    let t30a = t30.wrapping_add(t25);
    let t31 = t31a.wrapping_add(t24a);

    let t20 = t27a
        .wrapping_sub(t20a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t27 = t27a
        .wrapping_add(t20a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t21a = t26
        .wrapping_sub(t21)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t26a = t26
        .wrapping_add(t21)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t22 = t25a
        .wrapping_sub(t22a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t25 = t25a
        .wrapping_add(t22a)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t23a = t24
        .wrapping_sub(t23)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);
    let t24a = t24
        .wrapping_add(t23)
        .wrapping_mul(c(11585))
        .wrapping_add(c(1 << 13))
        .shr(14);

    out[0] = P::coef_trunc(t0.wrapping_add(t31).to_i64());
    out[1] = P::coef_trunc(t1.wrapping_add(t30a).to_i64());
    out[2] = P::coef_trunc(t2.wrapping_add(t29).to_i64());
    out[3] = P::coef_trunc(t3.wrapping_add(t28a).to_i64());
    out[4] = P::coef_trunc(t4.wrapping_add(t27).to_i64());
    out[5] = P::coef_trunc(t5a.wrapping_add(t26a).to_i64());
    out[6] = P::coef_trunc(t6a.wrapping_add(t25).to_i64());
    out[7] = P::coef_trunc(t7.wrapping_add(t24a).to_i64());
    out[8] = P::coef_trunc(t8.wrapping_add(t23a).to_i64());
    out[9] = P::coef_trunc(t9a.wrapping_add(t22).to_i64());
    out[10] = P::coef_trunc(t10.wrapping_add(t21a).to_i64());
    out[11] = P::coef_trunc(t11a.wrapping_add(t20).to_i64());
    out[12] = P::coef_trunc(t12a.wrapping_add(t19a).to_i64());
    out[13] = P::coef_trunc(t13.wrapping_add(t18).to_i64());
    out[14] = P::coef_trunc(t14a.wrapping_add(t17a).to_i64());
    out[15] = P::coef_trunc(t15.wrapping_add(t16).to_i64());
    out[16] = P::coef_trunc(t15.wrapping_sub(t16).to_i64());
    out[17] = P::coef_trunc(t14a.wrapping_sub(t17a).to_i64());
    out[18] = P::coef_trunc(t13.wrapping_sub(t18).to_i64());
    out[19] = P::coef_trunc(t12a.wrapping_sub(t19a).to_i64());
    out[20] = P::coef_trunc(t11a.wrapping_sub(t20).to_i64());
    out[21] = P::coef_trunc(t10.wrapping_sub(t21a).to_i64());
    out[22] = P::coef_trunc(t9a.wrapping_sub(t22).to_i64());
    out[23] = P::coef_trunc(t8.wrapping_sub(t23a).to_i64());
    out[24] = P::coef_trunc(t7.wrapping_sub(t24a).to_i64());
    out[25] = P::coef_trunc(t6a.wrapping_sub(t25).to_i64());
    out[26] = P::coef_trunc(t5a.wrapping_sub(t26a).to_i64());
    out[27] = P::coef_trunc(t4.wrapping_sub(t27).to_i64());
    out[28] = P::coef_trunc(t3.wrapping_sub(t28a).to_i64());
    out[29] = P::coef_trunc(t2.wrapping_sub(t29).to_i64());
    out[30] = P::coef_trunc(t1.wrapping_sub(t30a).to_i64());
    out[31] = P::coef_trunc(t0.wrapping_sub(t31).to_i64());
}

fn iwht4_1d<P: Pixel>(inp: &[i64], out: &mut [i64], pass: usize) {
    let i = |x: usize| P::DctInt::from_i64(inp[x]);
    let (mut t0, mut t1, mut t2, mut t3);
    if pass == 0 {
        t0 = i(0).shr(2);
        t1 = i(3).shr(2);
        t2 = i(1).shr(2);
        t3 = i(2).shr(2);
    } else {
        t0 = i(0);
        t1 = i(3);
        t2 = i(1);
        t3 = i(2);
    }
    t0 = t0.wrapping_add(t2);
    t3 = t3.wrapping_sub(t1);
    let t4 = t0.wrapping_sub(t3).shr(1);
    t1 = t4.wrapping_sub(t1);
    t2 = t4.wrapping_sub(t2);
    t0 = t0.wrapping_sub(t1);
    t3 = t3.wrapping_add(t2);
    out[0] = P::coef_trunc(t0.to_i64());
    out[1] = P::coef_trunc(t1.to_i64());
    out[2] = P::coef_trunc(t2.to_i64());
    out[3] = P::coef_trunc(t3.to_i64());
}

fn tx_1d<P: Pixel>(size: usize, kind: TxfmKind, inp: &[i64], out: &mut [i64], pass: usize) {
    match (size, kind) {
        (4, TxfmKind::Dct) => idct4_1d::<P>(inp, out),
        (4, TxfmKind::Adst) => iadst4_1d::<P>(inp, out),
        (4, TxfmKind::Wht) => iwht4_1d::<P>(inp, out, pass),
        (8, TxfmKind::Dct) => idct8_1d::<P>(inp, out),
        (8, TxfmKind::Adst) => iadst8_1d::<P>(inp, out),
        (16, TxfmKind::Dct) => idct16_1d::<P>(inp, out),
        (16, TxfmKind::Adst) => iadst16_1d::<P>(inp, out),
        (32, TxfmKind::Dct) => idct32_1d::<P>(inp, out),
        _ => unreachable!("invalid transform"),
    }
}

/// `itxfm_wrapper()` from vp9dsp_template.c.
#[allow(clippy::too_many_arguments)]
fn itxfm_add_impl<P: Pixel>(
    bpp: u32,
    dst: &mut [u8],
    dst_stride: usize,
    block: &mut [u8],
    coef_base: usize,
    eob: usize,
    size: usize,
    bits: u32,
    ta: TxfmKind,
    tb: TxfmKind,
) {
    let has_dconly = ta == TxfmKind::Dct && tb == TxfmKind::Dct;
    if has_dconly && eob == 1 {
        let b0 = P::coef_read(block, coef_base);
        let t = (((b0.wrapping_mul(11585).wrapping_add(1 << 13)) >> 14)
            .wrapping_mul(11585)
            .wrapping_add(1 << 13))
            >> 14;
        P::coef_write(block, coef_base, 0);
        for i in 0..size {
            for j in 0..size {
                let add = if bits != 0 {
                    (t.wrapping_add(1 << (bits - 1))) >> bits
                } else {
                    t
                };
                let off = i * dst_stride + j * P::BYTES;
                let d = P::read(dst, off);
                P::write(dst, off, P::clip_i64(d.to_i64() + add, bpp));
            }
        }
        return;
    }

    let mut tmp = [0i64; 32 * 32];
    let mut col = [0i64; 32];
    let mut row = [0i64; 32];
    for i in 0..size {
        for x in 0..size {
            col[x] = P::coef_read(block, coef_base + i + x * size);
        }
        tx_1d::<P>(size, ta, &col, &mut row, 0);
        tmp[i * size..i * size + size].copy_from_slice(&row[..size]);
    }
    for j in 0..size * size {
        P::coef_write(block, coef_base + j, 0);
    }
    let mut out = [0i64; 32];
    for i in 0..size {
        for x in 0..size {
            col[x] = tmp[i + x * size];
        }
        tx_1d::<P>(size, tb, &col, &mut out, 1);
        for j in 0..size {
            let v = if bits != 0 {
                (out[j].wrapping_add(1 << (bits - 1))) >> bits
            } else {
                out[j]
            };
            let off = i * dst_stride + j * P::BYTES;
            let d = P::read(dst, off);
            P::write(dst, off, P::clip_i64(d.to_i64() + v, bpp));
        }
    }
}

// ============================================================================
// Motion compensation (vp9dsp_template.c)
// ============================================================================

fn copy_pixels<P: Pixel>(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
) {
    for y in 0..h {
        let row_off = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let v = P::read(src, (row_off + x as isize * P::BYTES as isize) as usize);
            P::write(dst, y * dst_stride + x * P::BYTES, v);
        }
    }
}

fn avg_pixels<P: Pixel>(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
) {
    for y in 0..h {
        let row_off = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let v = P::read(src, (row_off + x as isize * P::BYTES as isize) as usize);
            let off = y * dst_stride + x * P::BYTES;
            let d = P::read(dst, off);
            P::write(dst, off, P::avg(d, v));
        }
    }
}

/// `do_8tap_1d_c()`.  `ds` is the byte distance between adjacent taps
/// (`sizeof(pixel)` horizontally, `src_stride` vertically).
#[allow(clippy::too_many_arguments)]
fn tap_1d<P: Pixel>(
    bpp: u32,
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    ds: isize,
    filter: &[i16; 8],
    avg: bool,
) {
    for y in 0..h {
        let row_off = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                let off = row_off + ds * (k as isize - 3) + x as isize * P::BYTES as isize;
                debug_assert!(off >= 0, "8tap source underflow");
                sum += i64::from(filter[k]) * i64::from(P::read(src, off as usize).to_u32());
            }
            let v = P::clip_i64((sum + 64) >> 7, bpp);
            let off = y * dst_stride + x * P::BYTES;
            let d = P::read(dst, off);
            P::write(dst, off, if avg { P::avg(d, v) } else { v });
        }
    }
}

/// `do_8tap_2d_c()`.
#[allow(clippy::too_many_arguments)]
fn tap_2d<P: Pixel>(
    bpp: u32,
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    fx: &[i16; 8],
    fy: &[i16; 8],
    avg: bool,
) {
    let mut tmp = vec![P::default(); 64 * 71];
    for r in 0..h + 7 {
        let row_off = src_off + (r as isize - 3) * src_stride as isize;
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                let off = row_off + (x as isize + k as isize - 3) * P::BYTES as isize;
                debug_assert!(off >= 0, "8tap2d source underflow");
                sum += i64::from(fx[k]) * i64::from(P::read(src, off as usize).to_u32());
            }
            tmp[r * 64 + x] = P::clip_i64((sum + 64) >> 7, bpp);
        }
    }
    for r in 0..h {
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += i64::from(fy[k]) * i64::from(tmp[(r + k) * 64 + x].to_u32());
            }
            let v = P::clip_i64((sum + 64) >> 7, bpp);
            let off = r * dst_stride + x * P::BYTES;
            let d = P::read(dst, off);
            P::write(dst, off, if avg { P::avg(d, v) } else { v });
        }
    }
}

/// `do_bilin_1d_c()`.  `ds` is the byte distance to the next pixel.
#[allow(clippy::too_many_arguments)]
fn bilin_1d<P: Pixel>(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    ds: isize,
    mxy: i32,
    avg: bool,
) {
    for y in 0..h {
        let row_off = src_off + y as isize * src_stride as isize;
        for x in 0..w {
            let off0 = row_off + x as isize * P::BYTES as isize;
            debug_assert!(off0 >= 0 && off0 + ds >= 0, "bilin source underflow");
            let s0 = P::read(src, off0 as usize).to_i64();
            let s1 = P::read(src, (off0 + ds) as usize).to_i64();
            let v = s0 + ((i64::from(mxy) * (s1 - s0) + 8) >> 4);
            let val = if avg {
                let d = P::read(dst, y * dst_stride + x * P::BYTES).to_i64();
                (d + v + 1) >> 1
            } else {
                v
            };
            P::write(dst, y * dst_stride + x * P::BYTES, P::from_u64(val as u64));
        }
    }
}

/// `do_bilin_2d_c()`.
#[allow(clippy::too_many_arguments)]
fn bilin_2d<P: Pixel>(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    mx: i32,
    my: i32,
    avg: bool,
) {
    let mut tmp = vec![P::default(); 64 * 65];
    for r in 0..h + 1 {
        let row_off = src_off + r as isize * src_stride as isize;
        for x in 0..w {
            let off0 = row_off + x as isize * P::BYTES as isize;
            debug_assert!(off0 >= 0, "bilin2d source underflow");
            let s0 = P::read(src, off0 as usize).to_i64();
            let s1 = P::read(src, (off0 + P::BYTES as isize) as usize).to_i64();
            let v = s0 + ((i64::from(mx) * (s1 - s0) + 8) >> 4);
            tmp[r * 64 + x] = P::from_u64(v as u64);
        }
    }
    for r in 0..h {
        for x in 0..w {
            let s0 = tmp[r * 64 + x].to_i64();
            let s1 = tmp[(r + 1) * 64 + x].to_i64();
            let v = s0 + ((i64::from(my) * (s1 - s0) + 8) >> 4);
            let val = if avg {
                let d = P::read(dst, r * dst_stride + x * P::BYTES).to_i64();
                (d + v + 1) >> 1
            } else {
                v
            };
            P::write(dst, r * dst_stride + x * P::BYTES, P::from_u64(val as u64));
        }
    }
}

/// `do_scaled_8tap_c()`.
#[allow(clippy::too_many_arguments)]
fn scaled_tap<P: Pixel>(
    bpp: u32,
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    filters: &[[i16; 8]; 16],
    avg: bool,
) {
    let tmp_h = (((h as i32 - 1) * dy + my) >> 4) + 8;
    let mut tmp = vec![P::default(); 64 * 135];
    // First pass: horizontal 8-tap with a per-column fractional step.
    for r in 0..tmp_h as usize {
        let row_off = src_off + (r as isize - 3) * src_stride as isize;
        let mut imx = mx;
        let mut ioff: i32 = 0;
        for x in 0..w {
            let f = &filters[imx as usize];
            let mut sum = 0i64;
            for k in 0..8 {
                let off = row_off + (ioff as isize + k as isize - 3) * P::BYTES as isize;
                debug_assert!(off >= 0, "scaled 8tap source underflow");
                sum += i64::from(f[k]) * i64::from(P::read(src, off as usize).to_u32());
            }
            tmp[r * 64 + x] = P::clip_i64((sum + 64) >> 7, bpp);
            imx += dx;
            ioff += imx >> 4;
            imx &= 0xf;
        }
    }
    // Second pass: vertical 8-tap with a per-row fractional step.
    let mut my = my;
    let mut tmp_row: usize = 3;
    for r in 0..h {
        let f = &filters[my as usize];
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                let idx = (tmp_row + k - 3) * 64 + x;
                sum += i64::from(f[k]) * i64::from(tmp[idx].to_u32());
            }
            let v = P::clip_i64((sum + 64) >> 7, bpp);
            let off = r * dst_stride + x * P::BYTES;
            let d = P::read(dst, off);
            P::write(dst, off, if avg { P::avg(d, v) } else { v });
        }
        my += dy;
        tmp_row += (my >> 4) as usize;
        my &= 0xf;
    }
}

/// `do_scaled_bilin_c()`.
#[allow(clippy::too_many_arguments)]
fn scaled_bilin<P: Pixel>(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    avg: bool,
) {
    let tmp_h = (((h as i32 - 1) * dy + my) >> 4) + 2;
    let mut tmp = vec![P::default(); 64 * 129];
    for r in 0..tmp_h as usize {
        let row_off = src_off + r as isize * src_stride as isize;
        let mut imx = mx;
        let mut ioff: i32 = 0;
        for x in 0..w {
            let off0 = row_off + ioff as isize * P::BYTES as isize;
            debug_assert!(off0 >= 0, "scaled bilin source underflow");
            let s0 = P::read(src, off0 as usize).to_i64();
            let s1 = P::read(src, (off0 + P::BYTES as isize) as usize).to_i64();
            let v = s0 + ((i64::from(imx) * (s1 - s0) + 8) >> 4);
            tmp[r * 64 + x] = P::from_u64(v as u64);
            imx += dx;
            ioff += imx >> 4;
            imx &= 0xf;
        }
    }
    let mut my = my;
    let mut tmp_row: usize = 0;
    for r in 0..h {
        for x in 0..w {
            let s0 = tmp[tmp_row * 64 + x].to_i64();
            let s1 = tmp[(tmp_row + 1) * 64 + x].to_i64();
            let v = s0 + ((i64::from(my) * (s1 - s0) + 8) >> 4);
            let val = if avg {
                let d = P::read(dst, r * dst_stride + x * P::BYTES).to_i64();
                (d + v + 1) >> 1
            } else {
                v
            };
            P::write(dst, r * dst_stride + x * P::BYTES, P::from_u64(val as u64));
        }
        my += dy;
        tmp_row += (my >> 4) as usize;
        my &= 0xf;
    }
}

// ============================================================================
// VP9DSPContext (scalar reference)
// ============================================================================

/// `VP9DSPContext` (vp9dsp.h).  Scalar C reference only; SIMD dispatch is
/// added by `rustmpeg-simd` in a later wave.
#[derive(Clone, Copy, Default)]
pub struct Vp9Dsp;

impl Vp9Dsp {
    /// `s->dsp.intra_pred[tx][mode]`.
    #[allow(clippy::too_many_arguments)]
    pub fn intra_pred<P: Pixel>(
        &self,
        bpp: u32,
        tx: usize,
        mode: u8,
        dst: &mut [u8],
        stride: usize,
        left: &[u8],
        top: &[u8],
    ) {
        let size = 4 << tx;
        match mode {
            VERT_PRED => intra_vert::<P>(size, dst, stride, top),
            HOR_PRED => intra_hor::<P>(size, dst, stride, left),
            DC_PRED => intra_dc::<P>(size, dst, stride, left, top),
            DIAG_DOWN_LEFT_PRED => intra_diag_downleft::<P>(size, dst, stride, top),
            DIAG_DOWN_RIGHT_PRED => {
                intra_diag_downright::<P>(size, dst, stride, left, top)
            }
            VERT_RIGHT_PRED => intra_vert_right::<P>(size, dst, stride, left, top),
            HOR_DOWN_PRED => intra_hor_down::<P>(size, dst, stride, left, top),
            VERT_LEFT_PRED => intra_vert_left::<P>(size, dst, stride, top),
            HOR_UP_PRED => intra_hor_up::<P>(size, dst, stride, left),
            TM_VP8_PRED => intra_tm::<P>(bpp, size, dst, stride, left, top),
            LEFT_DC_PRED => intra_dc_left::<P>(size, dst, stride, left),
            TOP_DC_PRED => intra_dc_top::<P>(size, dst, stride, top),
            DC_128_PRED => {
                let v = P::clip_i64(i64::from(128) << (bpp - 8), bpp);
                intra_dc_fill::<P>(size, dst, stride, v);
            }
            DC_127_PRED => {
                let v = P::clip_i64((i64::from(128) << (bpp - 8)) - 1, bpp);
                intra_dc_fill::<P>(size, dst, stride, v);
            }
            DC_129_PRED => {
                let v = P::clip_i64((i64::from(128) << (bpp - 8)) + 1, bpp);
                intra_dc_fill::<P>(size, dst, stride, v);
            }
            _ => unreachable!("invalid intra prediction mode"),
        }
    }

    /// `s->dsp.itxfm_add[tx][txtp]`.
    #[allow(clippy::too_many_arguments)]
    pub fn itxfm_add<P: Pixel>(
        &self,
        bpp: u32,
        tx: usize,
        txtp: TxfmType,
        dst: &mut [u8],
        stride: usize,
        block: &mut [u8],
        coef_base: usize,
        eob: usize,
    ) {
        let (size, bits) = match tx {
            TX_4X4 => (4, 4),
            TX_8X8 => (8, 5),
            TX_16X16 => (16, 6),
            TX_32X32 => (32, 6),
            4 => (4, 0), // lossless (WHT)
            _ => unreachable!("invalid transform size"),
        };
        // `init_idct(4, iwht_iwht_4x4)`: the lossless transform ignores txtp.
        let (ta, tb) = if tx == 4 {
            (TxfmKind::Wht, TxfmKind::Wht)
        } else {
            match txtp {
                TxfmType::DctDct => (TxfmKind::Dct, TxfmKind::Dct),
                TxfmType::DctAdst => (TxfmKind::Adst, TxfmKind::Dct),
                TxfmType::AdstDct => (TxfmKind::Dct, TxfmKind::Adst),
                TxfmType::AdstAdst => (TxfmKind::Adst, TxfmKind::Adst),
            }
        };
        itxfm_add_impl::<P>(
            bpp, dst, stride, block, coef_base, eob, size, bits, ta, tb,
        );
    }

    /// `s->dsp.mc[hsize][filter][put/avg][!!mx][!!my]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mc<P: Pixel>(
        &self,
        bpp: u32,
        w: usize,
        filter: usize,
        avg: bool,
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_off: isize,
        src_stride: usize,
        h: usize,
        mx: i32,
        my: i32,
    ) {
        if mx == 0 && my == 0 {
            if avg {
                avg_pixels::<P>(w, h, dst, dst_stride, src, src_off, src_stride);
            } else {
                copy_pixels::<P>(w, h, dst, dst_stride, src, src_off, src_stride);
            }
        } else if mx == 0 {
            if filter == FILTER_BILINEAR {
                bilin_1d::<P>(
                    w, h, dst, dst_stride, src, src_off, src_stride,
                    src_stride as isize, my, avg,
                );
            } else {
                let f = &SUBPEL_FILTERS[filter][my as usize];
                tap_1d::<P>(
                    bpp, w, h, dst, dst_stride, src, src_off, src_stride,
                    src_stride as isize, f, avg,
                );
            }
        } else if my == 0 {
            if filter == FILTER_BILINEAR {
                bilin_1d::<P>(
                    w, h, dst, dst_stride, src, src_off, src_stride,
                    P::BYTES as isize, mx, avg,
                );
            } else {
                let f = &SUBPEL_FILTERS[filter][mx as usize];
                tap_1d::<P>(
                    bpp, w, h, dst, dst_stride, src, src_off, src_stride,
                    P::BYTES as isize, f, avg,
                );
            }
        } else if filter == FILTER_BILINEAR {
            bilin_2d::<P>(w, h, dst, dst_stride, src, src_off, src_stride, mx, my, avg);
        } else {
            let fx = &SUBPEL_FILTERS[filter][mx as usize];
            let fy = &SUBPEL_FILTERS[filter][my as usize];
            tap_2d::<P>(
                bpp, w, h, dst, dst_stride, src, src_off, src_stride, fx, fy, avg,
            );
        }
    }

    /// `s->dsp.smc[hsize][filter][put/avg]`.
    #[allow(clippy::too_many_arguments)]
    pub fn smc<P: Pixel>(
        &self,
        bpp: u32,
        w: usize,
        filter: usize,
        avg: bool,
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_off: isize,
        src_stride: usize,
        h: usize,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
    ) {
        if filter == FILTER_BILINEAR {
            scaled_bilin::<P>(
                w, h, dst, dst_stride, src, src_off, src_stride, mx, my, dx, dy, avg,
            );
        } else {
            scaled_tap::<P>(
                bpp, w, h, dst, dst_stride, src, src_off, src_stride, mx, my, dx, dy,
                &SUBPEL_FILTERS[filter], avg,
            );
        }
    }
}

// ============================================================================
// check_intra_mode (vp9recon.c)
// ============================================================================

/// `check_intra_mode()`: fills the top (`a`, the C `a_buf`) and left (`l`)
/// reference arrays and returns the effective prediction mode.
///
/// The C fast path aliases `a` into the frame / `intra_pred_data`; this port
/// always copies (bit-identical, the DSP only observes the bytes).
#[allow(clippy::too_many_arguments)]
fn check_intra_mode<P: Pixel>(
    s: &Vp9Context<P>,
    td: &Vp9TileData<P>,
    mode_in: u8,
    a: &mut [u8],
    l: &mut [u8],
    p: usize,
    bx: isize,
    by: isize,
    x: usize,
    w: usize,
    y: usize,
    tx: usize,
) -> u8 {
    let ss_h = if p > 0 { s.ss_h } else { 0 };
    let ss_v = if p > 0 { s.ss_v } else { 0 };
    let have_top = td.row > 0 || y > 0;
    let have_left = td.col > td.tile_col_start || x > 0;
    let have_right = x < w - 1;
    let bpp = u32::from(s.bpp);
    let mode = MODE_CONV[mode_in as usize][usize::from(have_left)][usize::from(have_top)];
    let edges = EDGES[mode as usize];
    let size = 4 << tx;

    let cur = s.frames[CUR_FRAME].tf.f.clone();
    let cur_b = cur.borrow();
    let top_px = |k: usize| -> P {
        if td.row & 7 == 0 && y == 0 {
            let idx = s.ipd_off(p) + (td.col * (8 >> ss_h) + x * 4 + k) * P::BYTES;
            P::read(&s.intra_pred_data, idx)
        } else {
            cur_b.get_clamped::<P>(p, bx + k as isize, by - 1)
        }
    };
    let topleft_px = || -> P {
        if td.row & 7 == 0 && y == 0 {
            let idx = s.ipd_off(p) + (td.col * (8 >> ss_h) + x * 4) * P::BYTES;
            if idx < P::BYTES {
                P::default()
            } else {
                P::read(&s.intra_pred_data, idx - P::BYTES)
            }
        } else {
            cur_b.get_clamped::<P>(p, bx - 1, by - 1)
        }
    };
    let put_top = |a: &mut [u8], k: usize, v: P| P::write(a, 32 + k * P::BYTES, v);
    let put_topleft = |a: &mut [u8], v: P| P::write(a, 32 - P::BYTES, v);
    let get_top = |a: &[u8], k: usize| P::read(a, 32 + k * P::BYTES);

    if edges & EDGE_TOP != 0 {
        let n_px_need = size;
        let n_px_have = (((s.cols - td.col) << (1 - ss_h)) as isize - x as isize) as usize * 4;
        let n_px_need_tr = if tx == TX_4X4 && edges & EDGE_TOPRIGHT != 0 && have_right {
            4
        } else {
            0
        };

        // Always take the copy path (see function docs).
        if have_top {
            if n_px_need <= n_px_have {
                for k in 0..n_px_need {
                    put_top(a, k, top_px(k));
                }
            } else {
                for k in 0..n_px_have {
                    put_top(a, k, top_px(k));
                }
                let v = if n_px_have > 0 {
                    top_px(n_px_have - 1)
                } else {
                    P::default()
                };
                for k in n_px_have..n_px_need {
                    put_top(a, k, v);
                }
            }
        } else {
            let v = P::clip_i64((i64::from(128) << (bpp - 8)) - 1, bpp);
            for k in 0..n_px_need {
                put_top(a, k, v);
            }
        }
        if tx == TX_4X4 && edges & EDGE_TOPRIGHT != 0 {
            if have_top && have_right && n_px_need + n_px_need_tr <= n_px_have {
                for k in 4..8 {
                    put_top(a, k, top_px(k));
                }
            } else {
                let v = get_top(a, 3);
                for k in 4..8 {
                    put_top(a, k, v);
                }
            }
        }
        if edges & EDGE_TOPLEFT != 0 {
            let v = if have_left && have_top {
                topleft_px()
            } else if have_top {
                P::clip_i64((i64::from(128) << (bpp - 8)) + 1, bpp)
            } else {
                P::clip_i64((i64::from(128) << (bpp - 8)) - 1, bpp)
            };
            put_topleft(a, v);
        }
    }

    if edges & EDGE_LEFT != 0 {
        if have_left {
            let n_px_need = size;
            let n_px_have = (((s.rows - td.row) << (1 - ss_v)) as isize - y as isize) as usize * 4;
            let invert = edges & EDGE_INVERT_LEFT != 0;
            let get = |k: usize| cur_b.get_clamped::<P>(p, bx - 1, by + k as isize);
            if invert {
                let n = n_px_need.min(n_px_have);
                for k in 0..n {
                    P::write(l, k * P::BYTES, get(k));
                }
                if n_px_need > n_px_have {
                    let v = if n_px_have > 0 {
                        P::read(l, (n_px_have - 1) * P::BYTES)
                    } else {
                        P::default()
                    };
                    for k in n_px_have..n_px_need {
                        P::write(l, k * P::BYTES, v);
                    }
                }
            } else {
                let n = n_px_need.min(n_px_have);
                for k in 0..n {
                    P::write(l, (n_px_need - 1 - k) * P::BYTES, get(k));
                }
                if n_px_need > n_px_have {
                    let v = P::read(l, (n_px_need - n_px_have) * P::BYTES);
                    for k in 0..(n_px_need - n_px_have) {
                        P::write(l, k * P::BYTES, v);
                    }
                }
            }
        } else {
            let v = P::clip_i64((i64::from(128) << (bpp - 8)) + 1, bpp);
            for k in 0..size {
                P::write(l, k * P::BYTES, v);
            }
        }
    }

    mode
}

// ============================================================================
// intra_recon (vp9recon.c)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn intra_recon<P: Pixel>(td: &mut Vp9TileData<P>, _y_off: isize, _uv_off: isize) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let b = td.b;
    let row = td.row;
    let col = td.col;
    let bpp = u32::from(s.bpp);
    let mut w4 = usize::from(BWH_TAB[1][b.bs][0]) << 1;
    let h4 = usize::from(BWH_TAB[1][b.bs][1]) << 1;
    let mut end_x = (2 * (s.cols - col)).min(w4);
    let mut end_y = (2 * (s.rows - row)).min(h4);
    let tx_abs = 4 * usize::from(s.lossless) + b.tx;
    let uvtx_abs = b.uvtx + 4 * usize::from(s.lossless);
    let cur = s.frames[CUR_FRAME].tf.f.clone();

    // Luma.
    let step1d = 1usize << b.tx;
    let step = 1usize << (b.tx * 2);
    let mut n = 0usize;
    let mut y = 0usize;
    while y < end_y {
        let mut x = 0usize;
        while x < end_x {
            let mode = b.mode[if b.bs > BS_8x8 && b.tx == TX_4X4 {
                y * 2 + x
            } else {
                0
            }];
            let txtp = INTRA_TXFM_TYPE[mode as usize];
            let eob = if b.skip != 0 {
                0
            } else {
                usize::from(td.eob[n])
            };
            let bx = col as isize * 8 + x as isize * 4;
            let by = row as isize * 8 + y as isize * 4;
            let mut a = [0u8; 96];
            let mut l = [0u8; 64];
            let mode2 =
                check_intra_mode(&s, td, mode, &mut a, &mut l, 0, bx, by, x, w4, y, b.tx);
            {
                let mut cur_b = cur.borrow_mut();
                let off = td.dst_off[0] + y * 4 * td.y_stride + x * 4 * P::BYTES;
                let plane = &mut cur_b.data[0];
                let stride = td.y_stride;
                s.dsp.intra_pred::<P>(
                    bpp,
                    b.tx,
                    mode2,
                    &mut plane[off..],
                    stride,
                    &l,
                    &a,
                );
                if eob != 0 {
                    s.dsp.itxfm_add::<P>(
                        bpp,
                        tx_abs,
                        txtp,
                        &mut plane[off..],
                        stride,
                        &mut td.block,
                        16 * n,
                        eob,
                    );
                }
            }
            x += step1d;
            n += step;
        }
        y += step1d;
    }

    // Chroma.
    w4 >>= s.ss_h;
    end_x >>= s.ss_h;
    end_y >>= s.ss_v;
    let uvstep1d = 1usize << b.uvtx;
    let uvstep = 1usize << (b.uvtx * 2);
    for p in 0..2 {
        n = 0;
        let mut yy = 0usize;
        while yy < end_y {
            let mut x = 0usize;
            while x < end_x {
                let mode = b.uvmode;
                let eob = if b.skip != 0 {
                    0
                } else {
                    usize::from(td.uveob[p][n])
                };
                let bx = (col as isize * 8 >> s.ss_h) + x as isize * 4;
                let by = (row as isize * 8 >> s.ss_v) + yy as isize * 4;
                let mut a = [0u8; 96];
                let mut l = [0u8; 64];
                let mode2 = check_intra_mode(
                    &s, td, mode, &mut a, &mut l, p + 1, bx, by, x, w4, yy, b.uvtx,
                );
                {
                    let mut cur_b = cur.borrow_mut();
                    let off = td.dst_off[p + 1] + yy * 4 * td.uv_stride + x * 4 * P::BYTES;
                    let plane = &mut cur_b.data[p + 1];
                    let stride = td.uv_stride;
                    s.dsp.intra_pred::<P>(
                        bpp,
                        b.uvtx,
                        mode2,
                        &mut plane[off..],
                        stride,
                        &l,
                        &a,
                    );
                    if eob != 0 {
                        s.dsp.itxfm_add::<P>(
                            bpp,
                            uvtx_abs,
                            TxfmType::DctDct,
                            &mut plane[off..],
                            stride,
                            &mut td.uvblock[p],
                            16 * n,
                            eob,
                        );
                    }
                }
                x += uvstep1d;
                n += uvstep;
            }
            yy += uvstep1d;
        }
    }
}

/// `ff_vp9_intra_recon_8bpp()`.
pub fn ff_vp9_intra_recon_8bpp(td: &mut Vp9TileData<u8>, y_off: isize, uv_off: isize) {
    intra_recon::<u8>(td, y_off, uv_off);
}

/// `ff_vp9_intra_recon_16bpp()`.
pub fn ff_vp9_intra_recon_16bpp(td: &mut Vp9TileData<u16>, y_off: isize, uv_off: isize) {
    intra_recon::<u16>(td, y_off, uv_off);
}

// ============================================================================
// Motion compensation helpers (vp9recon.c)
// ============================================================================

/// `ROUNDED_DIV(a, b)` from common.h.
#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// `ROUNDED_DIV_MVx2(a, b)`.
#[inline]
fn rounded_div_mv2(a: &Vp9Mv, b: &Vp9Mv) -> Vp9Mv {
    Vp9Mv {
        x: rounded_div(i32::from(a.x) + i32::from(b.x), 2) as i16,
        y: rounded_div(i32::from(a.y) + i32::from(b.y), 2) as i16,
    }
}

/// `ROUNDED_DIV_MVx4(a, b, c, d)`.
#[inline]
fn rounded_div_mv4(a: &Vp9Mv, b: &Vp9Mv, c: &Vp9Mv, d: &Vp9Mv) -> Vp9Mv {
    Vp9Mv {
        x: rounded_div(
            i32::from(a.x) + i32::from(b.x) + i32::from(c.x) + i32::from(d.x),
            4,
        ) as i16,
        y: rounded_div(
            i32::from(a.y) + i32::from(b.y) + i32::from(c.y) + i32::from(d.y),
            4,
        ) as i16,
    }
}

/// `mc_luma_unscaled()`.
#[allow(clippy::too_many_arguments)]
fn mc_luma_unscaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    mv: &Vp9Mv,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let mut mx = i32::from(mv.x);
    let mut my = i32::from(mv.y);
    let y = y + (my >> 3) as isize;
    let x = x + (mx >> 3) as isize;
    let mut src_off = y * src_stride as isize + x * P::BYTES as isize;
    mx &= 7;
    my &= 7;
    let th = (y + bh as isize + 4 * isize::from(my != 0) + 7) >> 6;
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    let emu = x < isize::from(mx != 0) * 3
        || y < isize::from(my != 0) * 3
        || x + isize::from(mx != 0) * 4 > pic_w as isize - bw as isize
        || y + isize::from(my != 0) * 5 > pic_h as isize - bh as isize;
    if emu {
        let bw_emu = bw as i32 + i32::from(mx != 0) * 7;
        let bh_emu = bh as i32 + i32::from(my != 0) * 7;
        let sx = (x - isize::from(mx != 0) * 3) as i32;
        let sy = (y - isize::from(my != 0) * 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src,
            160,
            src_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        src_off = i32::from(my != 0) as isize * 3 * 160
            + i32::from(mx != 0) as isize * 3 * P::BYTES as isize;
        let src_stride = 160usize;
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            &td.edge_emu_buffer,
            src_off,
            src_stride,
            bh,
            mx << 1,
            my << 1,
        );
    } else {
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            src,
            src_off,
            src_stride,
            bh,
            mx << 1,
            my << 1,
        );
    }
}

/// `mc_chroma_unscaled()`.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_unscaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: usize,
    src_u: &[u8],
    src_u_stride: usize,
    src_v: &[u8],
    src_v_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    mv: &Vp9Mv,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let ss_h = s.ss_h;
    let ss_v = s.ss_v;
    let mut mx = i32::from(mv.x) * (1 << (1 - ss_h as i32));
    let mut my = i32::from(mv.y) * (1 << (1 - ss_v as i32));
    let y = y + (my >> 4) as isize;
    let x = x + (mx >> 4) as isize;
    let src_u_off = y * src_u_stride as isize + x * P::BYTES as isize;
    let src_v_off = y * src_v_stride as isize + x * P::BYTES as isize;
    mx &= 15;
    my &= 15;
    let th = (y + bh as isize + 4 * isize::from(my != 0) + 7) >> (6 - ss_v as i32);
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    let emu = x < isize::from(mx != 0) * 3
        || y < isize::from(my != 0) * 3
        || x + isize::from(mx != 0) * 4 > pic_w as isize - bw as isize
        || y + isize::from(my != 0) * 5 > pic_h as isize - bh as isize;
    if emu {
        let bw_emu = bw as i32 + i32::from(mx != 0) * 7;
        let bh_emu = bh as i32 + i32::from(my != 0) * 7;
        let sx = (x - isize::from(mx != 0) * 3) as i32;
        let sy = (y - isize::from(my != 0) * 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_u,
            160,
            src_u_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_u_off_emu = i32::from(my != 0) as isize * 3 * 160
            + i32::from(mx != 0) as isize * 3 * P::BYTES as isize;
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            &td.edge_emu_buffer,
            src_u_off_emu,
            160,
            bh,
            mx,
            my,
        );
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_v,
            160,
            src_v_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_v_off_emu = i32::from(my != 0) as isize * 3 * 160
            + i32::from(mx != 0) as isize * 3 * P::BYTES as isize;
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            &td.edge_emu_buffer,
            src_v_off_emu,
            160,
            bh,
            mx,
            my,
        );
    } else {
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            src_u,
            src_u_off,
            src_u_stride,
            bh,
            mx,
            my,
        );
        s.dsp.mc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            src_v,
            src_v_off,
            src_v_stride,
            bh,
            mx,
            my,
        );
    }
}

/// `mc_luma_scaled()`.
#[allow(clippy::too_many_arguments)]
fn mc_luma_scaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    in_mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    scale: &[u16; 2],
    step: &[u8; 2],
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let (cur_w, cur_h) = {
        let c = s.frames[CUR_FRAME].tf.f.borrow();
        (c.width, c.height)
    };
    let (ref_w, ref_h) = {
        let r = ref_frame.f.borrow();
        (r.width, r.height)
    };
    if cur_w == ref_w && cur_h == ref_h {
        mc_luma_unscaled::<P>(
            td, w, filter, avg, dst, dst_stride, src, src_stride, ref_frame, y, x, in_mv,
            bw, bh, pic_w, pic_h,
        );
        return;
    }
    let scale_mv = |n: i64, dim: usize| (n * i64::from(scale[dim])) >> 14;
    let lo_x = -((x + pw - px + 4) * 8);
    let hi_x = (s.cols as isize * 8 - x + px + 3) * 8;
    let lo_y = -((y + ph - py + 4) * 8);
    let hi_y = (s.rows as isize * 8 - y + py + 3) * 8;
    let mvx = i32::from(in_mv.x).clamp(lo_x as i32, hi_x as i32);
    let mvy = i32::from(in_mv.y).clamp(lo_y as i32, hi_y as i32);
    let mx = (scale_mv(i64::from(mvx) * 2, 0) + scale_mv((x * 16) as i64, 0)) as i32;
    let my = (scale_mv(i64::from(mvy) * 2, 1) + scale_mv((y * 16) as i64, 1)) as i32;
    let y = (my >> 4) as isize;
    let x = (mx >> 4) as isize;
    let mut src_off = y * src_stride as isize + x * P::BYTES as isize;
    let mx = mx & 15;
    let my = my & 15;
    let refbw_m1 = (((bw as i32 - 1) * i32::from(step[0])) + mx) >> 4;
    let refbh_m1 = (((bh as i32 - 1) * i32::from(step[1])) + my) >> 4;
    let th = (y + refbh_m1 as isize + 4 + 7) >> 6;
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    let emu = x < 3
        || y < 3
        || x + 4 >= pic_w as isize - refbw_m1 as isize
        || y + 5 >= pic_h as isize - refbh_m1 as isize;
    if emu {
        let bw_emu = refbw_m1 + 8;
        let bh_emu = refbh_m1 + 8;
        let sx = (x - 3) as i32;
        let sy = (y - 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src,
            288,
            src_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        src_off = 3 * 288 + 3 * P::BYTES as isize;
        let src_stride = 288usize;
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            &td.edge_emu_buffer,
            src_off,
            src_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    } else {
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst,
            dst_stride,
            src,
            src_off,
            src_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    }
}

/// `mc_chroma_scaled()`.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_scaled<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: usize,
    src_u: &[u8],
    src_u_stride: usize,
    src_v: &[u8],
    src_v_stride: usize,
    ref_frame: &ProgressFrame,
    y: isize,
    x: isize,
    in_mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    scale: &[u16; 2],
    step: &[u8; 2],
) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let ss_h = s.ss_h;
    let ss_v = s.ss_v;
    let (cur_w, cur_h) = {
        let c = s.frames[CUR_FRAME].tf.f.borrow();
        (c.width, c.height)
    };
    let (ref_w, ref_h) = {
        let r = ref_frame.f.borrow();
        (r.width, r.height)
    };
    if cur_w == ref_w && cur_h == ref_h {
        mc_chroma_unscaled::<P>(
            td, w, filter, avg, dst_u, dst_v, dst_stride, src_u, src_u_stride, src_v,
            src_v_stride, ref_frame, y, x, in_mv, bw, bh, pic_w, pic_h,
        );
        return;
    }
    let scale_mv = |n: i64, dim: usize| (n * i64::from(scale[dim])) >> 14;
    let mx: i32;
    let my: i32;
    if ss_h != 0 {
        // BUG https://code.google.com/p/webm/issues/detail?id=820
        let lo = -((x + pw - px + 4) * 16);
        let hi = (s.cols as isize * 4 - x + px + 3) * 16;
        let mvx = i32::from(in_mv.x).clamp(lo as i32, hi as i32);
        mx = (scale_mv(i64::from(mvx), 0)
            + (scale_mv((x * 16) as i64, 0) & !15)
            + (scale_mv((x * 32) as i64, 0) & 15)) as i32;
    } else {
        let lo = -((x + pw - px + 4) * 8);
        let hi = (s.cols as isize * 8 - x + px + 3) * 8;
        let mvx = i32::from(in_mv.x).clamp(lo as i32, hi as i32);
        mx = (scale_mv(i64::from(mvx) * 2, 0) + scale_mv((x * 16) as i64, 0)) as i32;
    }
    if ss_v != 0 {
        // BUG https://code.google.com/p/webm/issues/detail?id=820
        let lo = -((y + ph - py + 4) * 16);
        let hi = (s.rows as isize * 4 - y + py + 3) * 16;
        let mvy = i32::from(in_mv.y).clamp(lo as i32, hi as i32);
        my = (scale_mv(i64::from(mvy), 1)
            + (scale_mv((y * 16) as i64, 1) & !15)
            + (scale_mv((y * 32) as i64, 1) & 15)) as i32;
    } else {
        let lo = -((y + ph - py + 4) * 8);
        let hi = (s.rows as isize * 8 - y + py + 3) * 8;
        let mvy = i32::from(in_mv.y).clamp(lo as i32, hi as i32);
        my = (scale_mv(i64::from(mvy) * 2, 1) + scale_mv((y * 16) as i64, 1)) as i32;
    }
    let y = (my >> 4) as isize;
    let x = (mx >> 4) as isize;
    let src_u_off = y * src_u_stride as isize + x * P::BYTES as isize;
    let src_v_off = y * src_v_stride as isize + x * P::BYTES as isize;
    let mx = mx & 15;
    let my = my & 15;
    let refbw_m1 = (((bw as i32 - 1) * i32::from(step[0])) + mx) >> 4;
    let refbh_m1 = (((bh as i32 - 1) * i32::from(step[1])) + my) >> 4;
    let th = (y + refbh_m1 as isize + 4 + 7) >> (6 - ss_v as i32);
    ff_progress_frame_await(ref_frame, th.max(0) as i32);
    let emu = x < 3
        || y < 3
        || x + 4 >= pic_w as isize - refbw_m1 as isize
        || y + 5 >= pic_h as isize - refbh_m1 as isize;
    if emu {
        let bw_emu = refbw_m1 + 8;
        let bh_emu = refbh_m1 + 8;
        let sx = (x - 3) as i32;
        let sy = (y - 3) as i32;
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_u,
            288,
            src_u_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_u_off_emu = 3 * 288 + 3 * P::BYTES as isize;
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            &td.edge_emu_buffer,
            src_u_off_emu,
            288,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
        let edge = &mut td.edge_emu_buffer;
        (s.vdsp.emulated_edge_mc)(
            edge,
            src_v,
            288,
            src_v_stride as isize,
            bw_emu,
            bh_emu,
            sx,
            sy,
            pic_w as i32,
            pic_h as i32,
        );
        let src_v_off_emu = 3 * 288 + 3 * P::BYTES as isize;
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            &td.edge_emu_buffer,
            src_v_off_emu,
            288,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    } else {
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_u,
            dst_stride,
            src_u,
            src_u_off,
            src_u_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
        s.dsp.smc::<P>(
            u32::from(s.bpp),
            w,
            filter,
            avg,
            dst_v,
            dst_stride,
            src_v,
            src_v_off,
            src_v_stride,
            bh,
            mx,
            my,
            i32::from(step[0]),
            i32::from(step[1]),
        );
    }
}

/// `mc_luma_dir()` macro (both SCALED instantiations).
#[allow(clippy::too_many_arguments)]
fn mc_luma_dir<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    tref: &ProgressFrame,
    row: isize,
    col: isize,
    mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    scaled: bool,
    ref_idx: usize,
) {
    if scaled {
        let (scale, step) = {
            let s = td.s.borrow();
            (s.mvscale[ref_idx], s.mvstep[ref_idx])
        };
        mc_luma_scaled::<P>(
            td, w, filter, avg, dst, dst_stride, src, src_stride, tref, row, col, mv, px,
            py, pw, ph, bw, bh, pic_w, pic_h, &scale, &step,
        );
    } else {
        mc_luma_unscaled::<P>(
            td, w, filter, avg, dst, dst_stride, src, src_stride, tref, row, col, mv, bw,
            bh, pic_w, pic_h,
        );
    }
}

/// `mc_chroma_dir()` macro (both SCALED instantiations).
#[allow(clippy::too_many_arguments)]
fn mc_chroma_dir<P: Pixel>(
    td: &mut Vp9TileData<P>,
    w: usize,
    filter: usize,
    avg: bool,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    dst_stride: usize,
    src_u: &[u8],
    src_u_stride: usize,
    src_v: &[u8],
    src_v_stride: usize,
    tref: &ProgressFrame,
    row: isize,
    col: isize,
    mv: &Vp9Mv,
    px: isize,
    py: isize,
    pw: isize,
    ph: isize,
    bw: usize,
    bh: usize,
    pic_w: usize,
    pic_h: usize,
    scaled: bool,
    ref_idx: usize,
) {
    if scaled {
        let (scale, step) = {
            let s = td.s.borrow();
            (s.mvscale[ref_idx], s.mvstep[ref_idx])
        };
        mc_chroma_scaled::<P>(
            td, w, filter, avg, dst_u, dst_v, dst_stride, src_u, src_u_stride, src_v,
            src_v_stride, tref, row, col, mv, px, py, pw, ph, bw, bh, pic_w, pic_h, &scale,
            &step,
        );
    } else {
        mc_chroma_unscaled::<P>(
            td, w, filter, avg, dst_u, dst_v, dst_stride, src_u, src_u_stride, src_v,
            src_v_stride, tref, row, col, mv, bw, bh, pic_w, pic_h,
        );
    }
}

// ============================================================================
// inter_pred (vp9_mc_template.c, both SCALED instantiations)
// ============================================================================

/// `64 >> bwl` - the luma block width selected by `mc[bwl]`.
#[inline]
fn mc_width(bwl: usize) -> usize {
    64 >> bwl
}

/// The `vp9_mc_template.c` body.  `scaled` selects the `SCALED == 1`
/// instantiation (`inter_pred_scaled_*bpp`) vs `SCALED == 0`
/// (`inter_pred_*bpp`).
#[allow(clippy::too_many_arguments)]
fn inter_pred<P: Pixel>(td: &mut Vp9TileData<P>, scaled: bool) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let b = td.b;
    let row = td.row;
    let col = td.col;
    let ls_y = td.y_stride;
    let ls_uv = td.uv_stride;
    let ss_h = s.ss_h;
    let ss_v = s.ss_v;

    let tref1 = s.refs[s.refidx[b.ref_[0] as usize] as usize].clone();
    let ref1_rc = tref1.f.clone();
    let ref1 = ref1_rc.borrow();
    let mut w1 = ref1.width;
    let mut h1 = ref1.height;
    let tref2 = if b.comp != 0 {
        Some(s.refs[s.refidx[b.ref_[1] as usize] as usize].clone())
    } else {
        None
    };
    let ref2_rc = tref2.as_ref().map(|t| t.f.clone());
    let ref2 = ref2_rc.as_ref().map(|r| r.borrow());
    let mut w2 = ref2.as_ref().map(|r| r.width).unwrap_or(0);
    let mut h2 = ref2.as_ref().map(|r| r.height).unwrap_or(0);

    let cur_rc = s.frames[CUR_FRAME].tf.f.clone();
    let mut cur = cur_rc.borrow_mut();
    // `td.dst_off[]` holds absolute byte offsets (the C `uint8_t *dst[3]`).
    let (d0, rest) = cur.data.split_at_mut(1);
    let (d1, d2) = rest.split_at_mut(1);
    let dst0 = &mut d0[0][td.dst_off[0]..];
    let dst1 = &mut d1[0][td.dst_off[1]..];
    let dst2 = &mut d2[0][td.dst_off[2]..];

    let r0 = ref1.off(0, 0, 0);
    let r1 = ref1.off(1, 0, 0);
    let r2 = ref1.off(2, 0, 0);
    let src0 = &ref1.data[0][r0..];
    let src1 = &ref1.data[1][r1..];
    let src2 = &ref1.data[2][r2..];
    let (src2_0, src2_1, src2_2) = if let Some(rb) = ref2.as_ref() {
        let o0 = rb.off(0, 0, 0);
        let o1 = rb.off(1, 0, 0);
        let o2 = rb.off(2, 0, 0);
        (
            &rb.data[0][o0..],
            &rb.data[1][o1..],
            &rb.data[2][o2..],
        )
    } else {
        (src0, src1, src2)
    };
    let ls0 = ref1.linesize[0];
    let ls1 = ref1.linesize[1];
    let ls2 = ref1.linesize[2];
    let (ls2_0, ls2_1, ls2_2) = if let Some(rb) = ref2.as_ref() {
        (rb.linesize[0], rb.linesize[1], rb.linesize[2])
    } else {
        (ls0, ls1, ls2)
    };

    // ---- luma + chroma for ref1 (and ref2 when compound) ----
    //
    // The C macro `mc_luma_dir(td, mc[W][filter][avg], ...)` selects the
    // width W (0=64, 1=32, 2=16, 3=8, 4=4), the filter and put/avg; the
    // trailing `i` selects `mvscale/mvstep[b->ref[i]]` in the scaled case.
    if b.bs > BS_8x8 {
        let mut uvmv;
        if b.bs == BS_8x4 {
            // ---- BS_8x4 ----
            mc_luma_dir::<P>(
                td, 8, b.filter, false, dst0, ls_y, src0, ls0, &tref1,
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][0], 0, 0, 0, 0,
                8, 4, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            mc_luma_dir::<P>(
                td, 8, b.filter, false, &mut dst0[4 * ls_y..], ls_y, src0, ls0, &tref1,
                ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][0], 0, 0, 0, 0,
                8, 4, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            w1 = (w1 + ss_h as i32) >> ss_h;
            if ss_v != 0 {
                h1 = (h1 + 1) >> 1;
                uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[2][0]);
                mc_chroma_dir::<P>(
                    td, 8 >> ss_h, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 2) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                    0, 0, 0, 0, 8 >> ss_h, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
            } else {
                mc_chroma_dir::<P>(
                    td, 8 >> ss_h, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][0],
                    0, 0, 0, 0, 8 >> ss_h, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
                // BUG for 4:2:2 bs=8x4, libvpx uses the wrong block index
                // to get the motion vector for the bottom 4x4 block
                // https://code.google.com/p/webm/issues/detail?id=993
                uvmv = if ss_h == 0 {
                    b.mv[2][0]
                } else {
                    rounded_div_mv2(&b.mv[0][0], &b.mv[2][0])
                };
                mc_chroma_dir::<P>(
                    td, 8 >> ss_h, b.filter, false,
                    &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                    0, 0, 0, 0, 8 >> ss_h, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
            }
            if b.comp != 0 {
                mc_luma_dir::<P>(
                    td, 8, b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][1], 0, 0, 0, 0,
                    8, 4, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                mc_luma_dir::<P>(
                    td, 8, b.filter, true, &mut dst0[4 * ls_y..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][1], 0, 0, 0, 0,
                    8, 4, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                w2 = (w2 + ss_h as i32) >> ss_h;
                if ss_v != 0 {
                    h2 = (h2 + 1) >> 1;
                    uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[2][1]);
                    mc_chroma_dir::<P>(
                        td, 8 >> ss_h, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 2) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                        0, 0, 0, 0, 8 >> ss_h, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                } else {
                    mc_chroma_dir::<P>(
                        td, 8 >> ss_h, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][1],
                        0, 0, 0, 0, 8 >> ss_h, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                    uvmv = if ss_h == 0 {
                        b.mv[2][1]
                    } else {
                        rounded_div_mv2(&b.mv[0][1], &b.mv[2][1])
                    };
                    mc_chroma_dir::<P>(
                        td, 8 >> ss_h, b.filter, true,
                        &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, (col << (3 - ss_h)) as isize, &uvmv,
                        0, 0, 0, 0, 8 >> ss_h, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                }
            }
        } else if b.bs == BS_4x8 {
            // ---- BS_4x8 ----
            mc_luma_dir::<P>(
                td, 4, b.filter, false, dst0, ls_y, src0, ls0, &tref1,
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][0], 0, 0, 0, 0,
                4, 8, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            mc_luma_dir::<P>(
                td, 4, b.filter, false, &mut dst0[4 * P::BYTES..], ls_y, src0, ls0, &tref1,
                (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][0], 0, 0, 0, 0,
                4, 8, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            h1 = (h1 + ss_v as i32) >> ss_v;
            if ss_h != 0 {
                w1 = (w1 + 1) >> 1;
                uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[1][0]);
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << (3 - ss_v)) as isize, (col << 2) as isize, &uvmv,
                    0, 0, 0, 0, 4, 8 >> ss_v, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
            } else {
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << (3 - ss_v)) as isize, (col << 3) as isize, &b.mv[0][0],
                    0, 0, 0, 0, 4, 8 >> ss_v, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false,
                    &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << (3 - ss_v)) as isize, ((col << 3) + 4) as isize, &b.mv[1][0],
                    0, 0, 0, 0, 4, 8 >> ss_v, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
            }
            if b.comp != 0 {
                mc_luma_dir::<P>(
                    td, 4, b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][1], 0, 0, 0, 0,
                    4, 8, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                mc_luma_dir::<P>(
                    td, 4, b.filter, true, &mut dst0[4 * P::BYTES..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][1], 0, 0, 0, 0,
                    4, 8, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                h2 = (h2 + ss_v as i32) >> ss_v;
                if ss_h != 0 {
                    w2 = (w2 + 1) >> 1;
                    uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[1][1]);
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << (3 - ss_v)) as isize, (col << 2) as isize, &uvmv,
                        0, 0, 0, 0, 4, 8 >> ss_v, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                } else {
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << (3 - ss_v)) as isize, (col << 3) as isize, &b.mv[0][1],
                        0, 0, 0, 0, 4, 8 >> ss_v, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true,
                        &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << (3 - ss_v)) as isize, ((col << 3) + 4) as isize, &b.mv[1][1],
                        0, 0, 0, 0, 4, 8 >> ss_v, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                }
            }
        } else {
            // ---- BS_4x4 ----
            mc_luma_dir::<P>(
                td, 4, b.filter, false, dst0, ls_y, src0, ls0, &tref1,
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][0],
                0, 0, 8, 8, 4, 4, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            mc_luma_dir::<P>(
                td, 4, b.filter, false, &mut dst0[4 * P::BYTES..], ls_y, src0, ls0, &tref1,
                (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][0],
                4, 0, 8, 8, 4, 4, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            mc_luma_dir::<P>(
                td, 4, b.filter, false, &mut dst0[4 * ls_y..], ls_y, src0, ls0, &tref1,
                ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][0],
                0, 4, 8, 8, 4, 4, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            mc_luma_dir::<P>(
                td, 4, b.filter, false, &mut dst0[4 * ls_y + 4 * P::BYTES..], ls_y, src0, ls0, &tref1,
                ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][0],
                4, 4, 8, 8, 4, 4, w1 as usize, h1 as usize, scaled, b.ref_[0] as usize,
            );
            if ss_v != 0 {
                h1 = (h1 + 1) >> 1;
                if ss_h != 0 {
                    w1 = (w1 + 1) >> 1;
                    uvmv = rounded_div_mv4(&b.mv[0][0], &b.mv[1][0], &b.mv[2][0], &b.mv[3][0]);
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, false, dst1, dst2, ls_uv,
                        src1, ls1, src2, ls2, &tref1,
                        (row << 2) as isize, (col << 2) as isize, &uvmv,
                        0, 0, 4, 4, 4, 4, w1 as usize, h1 as usize,
                        scaled, b.ref_[0] as usize,
                    );
                } else {
                    uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[2][0]);
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, false, dst1, dst2, ls_uv,
                        src1, ls1, src2, ls2, &tref1,
                        (row << 2) as isize, (col << 3) as isize, &uvmv,
                        0, 0, 8, 4, 4, 4, w1 as usize, h1 as usize,
                        scaled, b.ref_[0] as usize,
                    );
                    uvmv = rounded_div_mv2(&b.mv[1][0], &b.mv[3][0]);
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, false,
                        &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                        src1, ls1, src2, ls2, &tref1,
                        (row << 2) as isize, ((col << 3) + 4) as isize, &uvmv,
                        4, 0, 8, 4, 4, 4, w1 as usize, h1 as usize,
                        scaled, b.ref_[0] as usize,
                    );
                }
            } else if ss_h != 0 {
                w1 = (w1 + 1) >> 1;
                uvmv = rounded_div_mv2(&b.mv[0][0], &b.mv[1][0]);
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, (col << 2) as isize, &uvmv,
                    0, 0, 4, 8, 4, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
                // BUG libvpx uses wrong block index for 4:2:2 bs=4x4
                // bottom block
                // https://code.google.com/p/webm/issues/detail?id=993
                uvmv = rounded_div_mv2(&b.mv[1][0], &b.mv[2][0]);
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false,
                    &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, (col << 2) as isize, &uvmv,
                    0, 4, 4, 8, 4, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
            } else {
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false, dst1, dst2, ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][0],
                    0, 0, 8, 8, 4, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false,
                    &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][0],
                    4, 0, 8, 8, 4, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false,
                    &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][0],
                    0, 4, 8, 8, 4, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
                mc_chroma_dir::<P>(
                    td, 4, b.filter, false,
                    &mut dst1[4 * ls_uv + 4 * P::BYTES..], &mut dst2[4 * ls_uv + 4 * P::BYTES..], ls_uv,
                    src1, ls1, src2, ls2, &tref1,
                    ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][0],
                    4, 4, 8, 8, 4, 4, w1 as usize, h1 as usize,
                    scaled, b.ref_[0] as usize,
                );
            }
            if b.comp != 0 {
                mc_luma_dir::<P>(
                    td, 4, b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, (col << 3) as isize, &b.mv[0][1],
                    0, 0, 8, 8, 4, 4, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                mc_luma_dir::<P>(
                    td, 4, b.filter, true, &mut dst0[4 * P::BYTES..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][1],
                    4, 0, 8, 8, 4, 4, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                mc_luma_dir::<P>(
                    td, 4, b.filter, true, &mut dst0[4 * ls_y..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][1],
                    0, 4, 8, 8, 4, 4, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                mc_luma_dir::<P>(
                    td, 4, b.filter, true, &mut dst0[4 * ls_y + 4 * P::BYTES..], ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                    ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][1],
                    4, 4, 8, 8, 4, 4, w2 as usize, h2 as usize, scaled, b.ref_[1] as usize,
                );
                if ss_v != 0 {
                    h2 = (h2 + 1) >> 1;
                    if ss_h != 0 {
                        w2 = (w2 + 1) >> 1;
                        uvmv = rounded_div_mv4(&b.mv[0][1], &b.mv[1][1], &b.mv[2][1], &b.mv[3][1]);
                        mc_chroma_dir::<P>(
                            td, 4, b.filter, true, dst1, dst2, ls_uv,
                            src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                            (row << 2) as isize, (col << 2) as isize, &uvmv,
                            0, 0, 4, 4, 4, 4, w2 as usize, h2 as usize,
                            scaled, b.ref_[1] as usize,
                        );
                    } else {
                        uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[2][1]);
                        mc_chroma_dir::<P>(
                            td, 4, b.filter, true, dst1, dst2, ls_uv,
                            src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                            (row << 2) as isize, (col << 3) as isize, &uvmv,
                            0, 0, 8, 4, 4, 4, w2 as usize, h2 as usize,
                            scaled, b.ref_[1] as usize,
                        );
                        uvmv = rounded_div_mv2(&b.mv[1][1], &b.mv[3][1]);
                        mc_chroma_dir::<P>(
                            td, 4, b.filter, true,
                            &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                            src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                            (row << 2) as isize, ((col << 3) + 4) as isize, &uvmv,
                            4, 0, 8, 4, 4, 4, w2 as usize, h2 as usize,
                            scaled, b.ref_[1] as usize,
                        );
                    }
                } else if ss_h != 0 {
                    w2 = (w2 + 1) >> 1;
                    uvmv = rounded_div_mv2(&b.mv[0][1], &b.mv[1][1]);
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, (col << 2) as isize, &uvmv,
                        0, 0, 4, 8, 4, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                    uvmv = rounded_div_mv2(&b.mv[1][1], &b.mv[2][1]);
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true,
                        &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, (col << 2) as isize, &uvmv,
                        0, 4, 4, 8, 4, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                } else {
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true, dst1, dst2, ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, (col << 3) as isize, &b.mv[0][1],
                        0, 0, 8, 8, 4, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true,
                        &mut dst1[4 * P::BYTES..], &mut dst2[4 * P::BYTES..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        (row << 3) as isize, ((col << 3) + 4) as isize, &b.mv[1][1],
                        4, 0, 8, 8, 4, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true,
                        &mut dst1[4 * ls_uv..], &mut dst2[4 * ls_uv..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, (col << 3) as isize, &b.mv[2][1],
                        0, 4, 8, 8, 4, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                    mc_chroma_dir::<P>(
                        td, 4, b.filter, true,
                        &mut dst1[4 * ls_uv + 4 * P::BYTES..], &mut dst2[4 * ls_uv + 4 * P::BYTES..], ls_uv,
                        src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                        ((row << 3) + 4) as isize, ((col << 3) + 4) as isize, &b.mv[3][1],
                        4, 4, 8, 8, 4, 4, w2 as usize, h2 as usize,
                        scaled, b.ref_[1] as usize,
                    );
                }
            }
        }
    } else {
        // ---- bs <= BS_8x8 ----
        let bwl = BWLOG_TAB[0][b.bs] as usize;
        let bw = usize::from(BWH_TAB[0][b.bs][0]) * 4;
        let bh = usize::from(BWH_TAB[0][b.bs][1]) * 4;
        let uvbw = usize::from(BWH_TAB[ss_h as usize][b.bs][0]) * 4;
        let uvbh = usize::from(BWH_TAB[ss_v as usize][b.bs][1]) * 4;

        mc_luma_dir::<P>(
            td, mc_width(bwl), b.filter, false, dst0, ls_y, src0, ls0, &tref1,
            (row << 3) as isize, (col << 3) as isize, &b.mv[0][0],
            0, 0, bw as isize, bh as isize, bw, bh, w1 as usize, h1 as usize,
            scaled, b.ref_[0] as usize,
        );
        w1 = (w1 + ss_h as i32) >> ss_h;
        h1 = (h1 + ss_v as i32) >> ss_v;
        mc_chroma_dir::<P>(
            td, mc_width(bwl + ss_h as usize), b.filter, false, dst1, dst2, ls_uv,
            src1, ls1, src2, ls2, &tref1,
            (row << (3 - ss_v)) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][0],
            0, 0, uvbw as isize, uvbh as isize, uvbw, uvbh, w1 as usize, h1 as usize,
            scaled, b.ref_[0] as usize,
        );
        if b.comp != 0 {
            mc_luma_dir::<P>(
                td, mc_width(bwl), b.filter, true, dst0, ls_y, src2_0, ls2_0, tref2.as_ref().unwrap(),
                (row << 3) as isize, (col << 3) as isize, &b.mv[0][1],
                0, 0, bw as isize, bh as isize, bw, bh, w2 as usize, h2 as usize,
                scaled, b.ref_[1] as usize,
            );
            w2 = (w2 + ss_h as i32) >> ss_h;
            h2 = (h2 + ss_v as i32) >> ss_v;
            mc_chroma_dir::<P>(
                td, mc_width(bwl + ss_h as usize), b.filter, true, dst1, dst2, ls_uv,
                src2_1, ls2_1, src2_2, ls2_2, tref2.as_ref().unwrap(),
                (row << (3 - ss_v)) as isize, (col << (3 - ss_h)) as isize, &b.mv[0][1],
                0, 0, uvbw as isize, uvbh as isize, uvbw, uvbh, w2 as usize, h2 as usize,
                scaled, b.ref_[1] as usize,
            );
        }
    }
}

/// `ff_vp9_inter_pred_8bpp()` (SCALED == 0).
pub fn ff_vp9_inter_pred_8bpp(td: &mut Vp9TileData<u8>) {
    inter_pred::<u8>(td, false);
}

/// `ff_vp9_inter_pred_16bpp()` (SCALED == 0).
pub fn ff_vp9_inter_pred_16bpp(td: &mut Vp9TileData<u16>) {
    inter_pred::<u16>(td, false);
}

/// `ff_vp9_inter_pred_scaled_8bpp()` (SCALED == 1).
pub fn ff_vp9_inter_pred_scaled_8bpp(td: &mut Vp9TileData<u8>) {
    inter_pred::<u8>(td, true);
}

/// `ff_vp9_inter_pred_scaled_16bpp()` (SCALED == 1).
pub fn ff_vp9_inter_pred_scaled_16bpp(td: &mut Vp9TileData<u16>) {
    inter_pred::<u16>(td, true);
}

// ============================================================================
// inter_recon (vp9recon.c)
// ============================================================================

/// `AVERROR_INVALIDDATA` (libavutil/error.h).
pub const AVERROR_INVALIDDATA: i32 = -((b'I' as i32) | (b'N' as i32) << 8 | (b'D' as i32) << 16 | (b'A' as i32) << 24);

#[allow(clippy::too_many_arguments)]
fn inter_recon<P: Pixel>(td: &mut Vp9TileData<P>) {
    let s_rc = td.s.clone();
    let s = s_rc.borrow();
    let b = td.b;
    let row = td.row;
    let col = td.col;
    let bpp = u32::from(s.bpp);

    if s.mvscale[b.ref_[0] as usize][0] == REF_INVALID_SCALE
        || (b.comp != 0 && s.mvscale[b.ref_[1] as usize][0] == REF_INVALID_SCALE)
    {
        if td.error_info == 0 {
            td.error_info = AVERROR_INVALIDDATA;
        }
        return;
    }

    if s.mvscale[b.ref_[0] as usize][0] != 0
        || (b.comp != 0 && s.mvscale[b.ref_[1] as usize][0] != 0)
    {
        inter_pred::<P>(td, true);
    } else {
        inter_pred::<P>(td, false);
    }

    if b.skip == 0 {
        // mostly copied from intra_recon()
        let w4 = usize::from(BWH_TAB[1][b.bs][0]) << 1;
        let h4 = usize::from(BWH_TAB[1][b.bs][1]) << 1;
        let step1d = 1usize << b.tx;
        let step = 1usize << (b.tx * 2);
        let end_x = (2 * (s.cols - col)).min(w4);
        let end_y = (2 * (s.rows - row)).min(h4);
        let tx = 4 * usize::from(s.lossless) + b.tx;
        let uvtx = b.uvtx + 4 * usize::from(s.lossless);
        let uvstep1d = 1usize << b.uvtx;
        let cur = s.frames[CUR_FRAME].tf.f.clone();

        // y itxfm add
        let mut n = 0usize;
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let eob = usize::from(td.eob[n]);
                if eob != 0 {
                    let mut cur_b = cur.borrow_mut();
                    let off = td.dst_off[0] + y * 4 * td.y_stride + x * 4 * P::BYTES;
                    let plane = &mut cur_b.data[0];
                    let stride = td.y_stride;
                    s.dsp.itxfm_add::<P>(
                        bpp,
                        tx,
                        TxfmType::DctDct,
                        &mut plane[off..],
                        stride,
                        &mut td.block,
                        16 * n,
                        eob,
                    );
                }
                x += step1d;
                n += step;
            }
            y += step1d;
        }

        // uv itxfm add
        let end_x = end_x >> s.ss_h;
        let end_y = end_y >> s.ss_v;
        let step = 1usize << (b.uvtx * 2);
        for p in 0..2 {
            n = 0;
            let mut y = 0usize;
            while y < end_y {
                let mut x = 0usize;
                while x < end_x {
                    let eob = usize::from(td.uveob[p][n]);
                    if eob != 0 {
                        let mut cur_b = cur.borrow_mut();
                        let off = td.dst_off[p + 1] + y * 4 * td.uv_stride + x * 4 * P::BYTES;
                        let plane = &mut cur_b.data[p + 1];
                        let stride = td.uv_stride;
                        s.dsp.itxfm_add::<P>(
                            bpp,
                            uvtx,
                            TxfmType::DctDct,
                            &mut plane[off..],
                            stride,
                            &mut td.uvblock[p],
                            16 * n,
                            eob,
                        );
                    }
                    x += uvstep1d;
                    n += step;
                }
                y += uvstep1d;
            }
        }
    }
}

/// `ff_vp9_inter_recon_8bpp()`.
pub fn ff_vp9_inter_recon_8bpp(td: &mut Vp9TileData<u8>) {
    inter_recon::<u8>(td);
}

/// `ff_vp9_inter_recon_16bpp()`.
pub fn ff_vp9_inter_recon_16bpp(td: &mut Vp9TileData<u16>) {
    inter_recon::<u16>(td);
}

// ============================================================================
// Unit tests (scalar reference DSP)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn a_buf(top: &[u8], tl: u8) -> [u8; 96] {
        let mut a = [0u8; 96];
        a[31] = tl;
        a[32..32 + top.len()].copy_from_slice(top);
        a
    }

    fn left_buf(left: &[u8]) -> [u8; 64] {
        let mut l = [0u8; 64];
        l[..left.len()].copy_from_slice(left);
        l
    }

    #[test]
    fn intra_4x4_vert_hor_dc() {
        let top = [50u8, 60, 70, 80, 90, 100, 110, 120];
        let left = [10u8, 20, 30, 40];
        let a = a_buf(&top, 5);
        let l = left_buf(&left);
        let mut dst = [0u8; 16];
        Vp9Dsp.intra_pred::<u8>(8, TX_4X4, VERT_PRED, &mut dst, 4, &l, &a);
        assert!(dst.chunks(4).all(|r| r == &[50, 60, 70, 80]));
        Vp9Dsp.intra_pred::<u8>(8, TX_4X4, HOR_PRED, &mut dst, 4, &l, &a);
        assert_eq!(
            dst,
            [40, 40, 40, 40, 30, 30, 30, 30, 20, 20, 20, 20, 10, 10, 10, 10]
        );
        Vp9Dsp.intra_pred::<u8>(8, TX_4X4, DC_PRED, &mut dst, 4, &l, &a);
        assert!(dst.iter().all(|v| *v == 45));
    }

    #[test]
    fn itxfm_dc_only() {
        let mut dst = [0u8; 16];
        let mut block = vec![0u8; 64 * 64 * 2];
        block[0..2].copy_from_slice(&100i16.to_ne_bytes());
        Vp9Dsp.itxfm_add::<u8>(8, TX_4X4, TxfmType::DctDct, &mut dst, 4, &mut block, 0, 1);
        assert!(dst.iter().all(|v| *v == 3));
    }

    #[test]
    fn mc_copy() {
        let src: Vec<u8> = (0..256).map(|i| (i * 7) as u8).collect();
        let mut dst = [0u8; 64];
        Vp9Dsp.mc::<u8>(8, 8, FILTER_8TAP_REGULAR, false, &mut dst, 8, &src, 0, 16, 8, 0, 0);
        for y in 0..8 {
            assert_eq!(&dst[y * 8..y * 8 + 8], &src[y * 16..y * 16 + 8]);
        }
    }

    #[test]
    fn subpel_filters_sum_to_128() {
        for f in 0..3 {
            for m in 0..16 {
                let sum: i32 = SUBPEL_FILTERS[f][m].iter().map(|v| i32::from(*v)).sum();
                assert_eq!(sum, 128, "filter {f} phase {m}");
            }
        }
    }
}



