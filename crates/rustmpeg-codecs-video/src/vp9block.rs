//! VP9 block decoding: mode info, coefficient tokens, edge masks.
//!
//! Clean-room 1:1 Rust port of FFmpeg release/9.1 `libavcodec/vp9block.c`,
//! together with the pieces of `vp9.h`, `vp9shared.h`, `vp9dec.h`,
//! `vpx_rac.h` and `vp89_rac.h` that this file touches, and the static
//! tables from `vp9data.c` it indexes.
//!
//! This module is **self-contained** (std only): it re-declares the small
//! set of structs/enums it needs instead of reaching into the sibling
//! `vp9` module, whose internals are private.  Every integer computation
//! is a literal, bit-exact transcription of the C; two's-complement
//! wrapping is expressed with `wrapping_*` exactly where C relies on it.
//!
//! Cross-file boundaries (`ff_vp9_fill_mv` from `vp9mvs.c`, the
//! `ff_vp9_{intra,inter}_recon_*` functions from `vp9recon.c`, and the
//! `s->dsp.mc` motion-compensation kernels from `vp9dsp_template.c`) are
//! modelled as the [`Vp9BlockOps`] trait.  The trait has empty default
//! bodies: this module provides every call site and every argument the C
//! computes, while the actual pixel/MV kernels live in their own modules.
//! With the default [`NoopOps`] the mode/coefficient/context/edge-mask
//! logic (the whole of `vp9block.c`) is fully functional and testable.
//!
//! The crate is `#![forbid(unsafe_code)]`; this port uses no `unsafe`.

// The `BS_16x32`-style constants mirror the C enum identifiers verbatim.
#![allow(non_upper_case_globals)]

// ============================================================================
// Constants (vp9.h / vp9shared.h)
// ============================================================================

// enum TxfmMode
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const N_TXFM_SIZES: usize = 4;
pub const TX_SWITCHABLE: usize = N_TXFM_SIZES;

// enum TxfmType
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[allow(non_camel_case_types)]
pub enum TxfmType {
    #[default]
    DCT_DCT,
    DCT_ADST,
    ADST_DCT,
    ADST_ADST,
}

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

// enum FilterMode
pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const N_FILTERS: usize = 4;
pub const FILTER_SWITCHABLE: usize = N_FILTERS;

// enum BlockPartition (vp9shared.h)
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_H: usize = 1;
pub const PARTITION_V: usize = 2;
pub const PARTITION_SPLIT: usize = 3;

// enum BlockLevel
pub const BL_64X64: usize = 0;
pub const BL_32X32: usize = 1;
pub const BL_16X16: usize = 2;
pub const BL_8X8: usize = 3;

// enum BlockSize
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

// enum InterPredMode
pub const NEARESTMV: u8 = 10;
pub const NEARMV: u8 = 11;
pub const ZEROMV: u8 = 12;
pub const NEWMV: u8 = 13;

// enum CompPredMode
pub const PRED_SINGLEREF: usize = 0;
pub const PRED_COMPREF: usize = 1;
pub const PRED_SWITCHABLE: usize = 2;

// ============================================================================
// Basic data structures (vp9shared.h / vp9dec.h)
// ============================================================================

/// `VP9mv` - packed `{ int16_t x, y }`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

impl Mv {
    /// `AV_RN32A` on a little-endian host.
    #[inline]
    pub fn to_u32(self) -> u32 {
        u32::from(self.x as u16) | (u32::from(self.y as u16) << 16)
    }

    #[inline]
    pub fn from_u32(v: u32) -> Self {
        Self {
            x: v as u16 as i16,
            y: (v >> 16) as u16 as i16,
        }
    }
}

/// `VP9mvrefPair`.
#[derive(Clone, Copy, Default)]
pub struct MvrefPair {
    pub mv: [Mv; 2],
    pub ref_: [i8; 2],
}

/// Segment feature data (`VP9BitstreamHeader.segmentation.feat[]`).
#[derive(Clone, Copy)]
pub struct SegFeat {
    pub q_enabled: bool,
    pub lf_enabled: bool,
    pub ref_enabled: bool,
    pub skip_enabled: bool,
    pub ref_val: u8,
    pub q_val: i16,
    pub lf_val: i8,
    pub qmul: [[i16; 2]; 2],
    pub lflvl: [[u8; 2]; 4],
}

impl Default for SegFeat {
    fn default() -> Self {
        Self {
            q_enabled: false,
            lf_enabled: false,
            ref_enabled: false,
            skip_enabled: false,
            ref_val: 0,
            q_val: 0,
            lf_val: 0,
            qmul: [[0; 2]; 2],
            lflvl: [[0; 2]; 4],
        }
    }
}

/// `VP9BitstreamHeader.segmentation`.
#[derive(Clone, Copy)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal: bool,
    pub absolute_vals: bool,
    pub prob: [u8; 7],
    pub pred_prob: [u8; 3],
    pub feat: [SegFeat; 8],
}

impl Default for Segmentation {
    fn default() -> Self {
        Self {
            enabled: false,
            update_map: false,
            temporal: false,
            absolute_vals: false,
            prob: [0; 7],
            pred_prob: [0; 3],
            feat: [SegFeat::default(); 8],
        }
    }
}

/// `VP9BitstreamHeader.lf_delta`.
#[derive(Clone, Copy)]
pub struct LfDelta {
    pub enabled: bool,
    pub updated: bool,
    pub mode: [i8; 2],
    pub ref_: [i8; 4],
}

impl Default for LfDelta {
    fn default() -> Self {
        Self {
            enabled: false,
            updated: false,
            mode: [0; 2],
            ref_: [0; 4],
        }
    }
}

/// `VP9BitstreamHeader.tiling`.
#[derive(Clone, Copy, Default)]
pub struct Tiling {
    pub log2_tile_cols: u32,
    pub log2_tile_rows: u32,
    pub tile_cols: usize,
    pub tile_rows: usize,
}

/// `VP9BitstreamHeader` (persistent per-stream header state).
#[derive(Clone)]
pub struct Header {
    pub profile: u8,
    pub bpp: u8,
    pub keyframe: bool,
    pub invisible: bool,
    pub errorres: bool,
    pub intraonly: bool,
    pub resetctx: u8,
    pub refreshrefmask: u8,
    pub highprecisionmvs: bool,
    pub filtermode: usize,
    pub allowcompinter: bool,
    pub refreshctx: bool,
    pub parallelmode: bool,
    pub framectxid: u8,
    pub use_last_frame_mvs: bool,
    pub refidx: [u8; 3],
    pub signbias: [u8; 3],
    pub fixcompref: u8,
    pub varcompref: [u8; 2],
    pub filter_level: u8,
    pub filter_sharpness: i8,
    pub lf_delta: LfDelta,
    pub yac_qi: u8,
    pub ydc_qdelta: i8,
    pub uvdc_qdelta: i8,
    pub uvac_qdelta: i8,
    pub lossless: bool,
    pub segmentation: Segmentation,
    pub txfmmode: usize,
    pub comppredmode: usize,
    pub tiling: Tiling,
    pub uncompressed_header_size: usize,
    pub compressed_header_size: usize,
}

impl Default for Header {
    fn default() -> Self {
        Self {
            profile: 0,
            bpp: 0,
            keyframe: false,
            invisible: false,
            errorres: false,
            intraonly: false,
            resetctx: 0,
            refreshrefmask: 0,
            highprecisionmvs: false,
            filtermode: FILTER_SWITCHABLE,
            allowcompinter: false,
            refreshctx: false,
            parallelmode: false,
            framectxid: 0,
            use_last_frame_mvs: false,
            refidx: [0; 3],
            signbias: [0; 3],
            fixcompref: 0,
            varcompref: [0; 2],
            filter_level: 0,
            filter_sharpness: -1,
            lf_delta: LfDelta::default(),
            yac_qi: 0,
            ydc_qdelta: 0,
            uvdc_qdelta: 0,
            uvac_qdelta: 0,
            lossless: false,
            segmentation: Segmentation::default(),
            txfmmode: TX_4X4,
            comppredmode: PRED_SINGLEREF,
            tiling: Tiling::default(),
            uncompressed_header_size: 0,
            compressed_header_size: 0,
        }
    }
}

/// `VP9Filter`: per-superblock loop filter strength and edge masks.
#[derive(Clone, Copy)]
pub struct Vp9Filter {
    pub level: [u8; 8 * 8],
    /// `mask[0=y, 1=uv][0=col, 1=row][8 rows][4: 0=16, 1=8, 2=4, 3=inner4]`
    pub mask: [[[[u8; 4]; 8]; 2]; 2],
}

impl Default for Vp9Filter {
    fn default() -> Self {
        Self {
            level: [0; 8 * 8],
            mask: [[[[0; 4]; 8]; 2]; 2],
        }
    }
}

/// `VP9Block`.
#[derive(Clone, Copy)]
pub struct Vp9Block {
    pub seg_id: u8,
    pub intra: u8,
    pub comp: u8,
    pub ref_: [u8; 2],
    pub mode: [u8; 4],
    pub uvmode: u8,
    pub skip: u8,
    pub filter: usize,
    pub mv: [[Mv; 2]; 4],
    pub bs: usize,
    pub tx: usize,
    pub uvtx: usize,
    pub bl: usize,
    pub bp: usize,
}

impl Default for Vp9Block {
    fn default() -> Self {
        Self {
            seg_id: 0,
            intra: 0,
            comp: 0,
            ref_: [0; 2],
            mode: [0; 4],
            uvmode: 0,
            skip: 0,
            filter: 0,
            mv: [[Mv::default(); 2]; 4],
            bs: 0,
            tx: 0,
            uvtx: 0,
            bl: 0,
            bp: 0,
        }
    }
}

/// Per-component motion vector probability model (`ProbContext.mv_comp[]`).
#[derive(Clone, Copy, Default)]
pub struct MvProb {
    pub sign: u8,
    pub classes: [u8; 10],
    pub class0: u8,
    pub bits: [u8; 10],
    pub class0_fp: [[u8; 3]; 2],
    pub fp: [u8; 3],
    pub class0_hp: u8,
    pub hp: u8,
}

/// `ProbContext` from vp9dec.h.
#[derive(Clone, Copy, Default)]
pub struct ProbContext {
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub filter: [[u8; 2]; 4],
    pub mv_mode: [[u8; 3]; 7],
    pub intra: [u8; 4],
    pub comp: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub comp_ref: [u8; 5],
    pub tx32p: [[u8; 3]; 2],
    pub tx16p: [[u8; 2]; 2],
    pub tx8p: [u8; 2],
    pub skip: [u8; 3],
    pub mv_joint: [u8; 3],
    pub mv_comp: [MvProb; 2],
    pub partition: [[[u8; 3]; 4]; 4],
}

/// `VP9Context.prob` (the current frame's probability model).  The
/// `prob_ctx[4]` adaptation contexts belong to `vp9.c` and are not part of
/// this module.
#[derive(Clone, Copy)]
pub struct Prob {
    pub p: ProbContext,
    pub coef: [[[[[[u8; 11]; 6]; 6]; 2]; 2]; 4],
}

impl Default for Prob {
    fn default() -> Self {
        Self {
            p: ProbContext::default(),
            coef: [[[[[[0; 11]; 6]; 6]; 2]; 2]; 4],
        }
    }
}

/// Per-component MV probability counts (`VP9TileData.counts.mv_comp[]`).
#[derive(Clone, Copy)]
pub struct MvCompCounts {
    pub sign: [u32; 2],
    pub classes: [u32; 11],
    pub class0: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fp: [[u32; 4]; 2],
    pub fp: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

impl Default for MvCompCounts {
    fn default() -> Self {
        Self {
            sign: [0; 2],
            classes: [0; 11],
            class0: [0; 2],
            bits: [[0; 2]; 10],
            class0_fp: [[0; 4]; 2],
            fp: [0; 4],
            class0_hp: [0; 2],
            hp: [0; 2],
        }
    }
}

/// `VP9TileData.counts` (symbol counts for probability adaptation).
#[derive(Clone, Copy)]
pub struct Counts {
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub filter: [[u32; 3]; 4],
    pub mv_mode: [[u32; 4]; 7],
    pub intra: [[u32; 2]; 4],
    pub comp: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub tx32p: [[u32; 4]; 2],
    pub tx16p: [[u32; 3]; 2],
    pub tx8p: [[u32; 2]; 2],
    pub skip: [[u32; 2]; 3],
    pub mv_joint: [u32; 4],
    pub mv_comp: [MvCompCounts; 2],
    pub partition: [[[u32; 4]; 4]; 4],
    pub coef: [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4],
    pub eob: [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4],
}

impl Default for Counts {
    fn default() -> Self {
        Self {
            y_mode: [[0; 10]; 4],
            uv_mode: [[0; 10]; 10],
            filter: [[0; 3]; 4],
            mv_mode: [[0; 4]; 7],
            intra: [[0; 2]; 4],
            comp: [[0; 2]; 5],
            single_ref: [[[0; 2]; 2]; 5],
            comp_ref: [[0; 2]; 5],
            tx32p: [[0; 4]; 2],
            tx16p: [[0; 3]; 2],
            tx8p: [[0; 2]; 2],
            skip: [[0; 2]; 3],
            mv_joint: [0; 4],
            mv_comp: [MvCompCounts::default(); 2],
            partition: [[[0; 4]; 4]; 4],
            coef: [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4],
            eob: [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4],
        }
    }
}

/// `VP9Frame` subset used by the block decoder: plane line sizes and the
/// base byte offset of each plane (always 0 in this safe model; the real
/// reconstruction module owns the pixel buffers).
#[derive(Clone, Copy, Default)]
pub struct Vp9Frame {
    pub linesize: [i32; 8],
    pub data: [usize; 8],
}

/// Where a reconstruction destination points: into a frame plane or into
/// one of the tile's temporary emu-edge buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dst {
    Frame { plane: usize, off: isize },
    Tmp { plane: usize, off: isize },
}

/// `block_structure` debug entry (AV1-style block logging, optional).
#[derive(Clone, Copy, Default)]
pub struct BlockStructure {
    pub row: u32,
    pub col: u32,
    pub block_size_idx_x: u32,
    pub block_size_idx_y: u32,
}

/// Cross-file kernel boundary (vp9mvs.c / vp9recon.c / vp9dsp_template.c).
///
/// Every method has an empty default body: this module supplies all call
/// sites and arguments, the pixel/MV kernels live in their own modules.
pub trait Vp9BlockOps {
    /// `ff_vp9_fill_mv(td, mv, mode, sb)` (vp9mvs.c).  `mv` aliases
    /// `b->mv[sub]`.
    fn fill_mv(
        &mut self,
        _c: &mut VpxRangeCoder,
        _td: &mut TileData,
        _mv: &mut [Mv; 2],
        _mode: u8,
        _sb: i32,
    ) {
    }

    /// `ff_vp9_intra_recon_8bpp(td, y_off, uv_off)` (vp9recon.c).
    fn intra_recon_8bpp(&mut self, _td: &mut TileData, _y_off: isize, _uv_off: isize) {}

    /// `ff_vp9_intra_recon_16bpp(td, y_off, uv_off)` (vp9recon.c).
    fn intra_recon_16bpp(&mut self, _td: &mut TileData, _y_off: isize, _uv_off: isize) {}

    /// `ff_vp9_inter_recon_8bpp(td)` (vp9recon.c).
    fn inter_recon_8bpp(&mut self, _td: &mut TileData) {}

    /// `ff_vp9_inter_recon_16bpp(td)` (vp9recon.c).
    fn inter_recon_16bpp(&mut self, _td: &mut TileData) {}

    /// `s->dsp.mc[n][0][0][0][0](dst, dst_stride, src, src_stride, h, mx, my)`.
    fn mc(
        &mut self,
        _n: usize,
        _dst: Dst,
        _dst_stride: usize,
        _src: Dst,
        _src_stride: usize,
        _h: usize,
        _mx: i32,
        _my: i32,
    ) {
    }
}

/// Default ops: every kernel is a no-op (see [`Vp9BlockOps`]).
pub struct NoopOps;

impl Vp9BlockOps for NoopOps {}

/// Per-tile mutable state (`VP9TileData`).
pub struct TileData {
    pub row: usize,
    pub row7: usize,
    pub col: usize,
    pub col7: usize,
    pub tile_col_start: usize,

    pub left_partition_ctx: [u8; 8],
    pub left_skip_ctx: [u8; 8],
    pub left_mode_ctx: [u8; 16],
    pub left_y_nnz_ctx: [u8; 16],
    pub left_uv_nnz_ctx: [[u8; 16]; 2],
    pub left_segpred_ctx: [u8; 8],
    pub left_txfm_ctx: [u8; 8],
    pub left_intra_ctx: [u8; 8],
    pub left_comp_ctx: [u8; 8],
    pub left_ref_ctx: [u8; 8],
    pub left_filter_ctx: [u8; 8],
    pub left_mv_ctx: [[Mv; 2]; 16],
    pub min_mv: Mv,
    pub max_mv: Mv,

    pub b: Vp9Block,

    /// Symbol counts for probability adaptation (`VP9TileData.counts`).
    pub counts: Counts,

    // coefficient buffers for one block (C advances pointers into frame-level
    // pools; this safe model reuses per-block buffers, see module docs).
    // Sized for 16-bpp: each coefficient is two i16 (AV_WN32A).
    pub block: [i16; 64 * 64 * 2],
    pub uvblock: [[i16; 32 * 32 * 2]; 2],
    pub eob: [u16; 16 * 16],
    pub uveob: [[u16; 8 * 8]; 2],

    // reconstruction destinations / emu-edge temporaries
    pub dst: [Dst; 3],
    pub y_stride: usize,
    pub uv_stride: usize,
    pub tmp_y: [u8; 64 * 64 * 2],
    pub tmp_uv: [[u8; 64 * 64 * 2]; 2],

    pub block_structure: Option<Vec<BlockStructure>>,
    pub nb_block_structure: usize,

    /// Set when an unsupported feature is hit inside a tile.
    pub error_info: i32,
}

impl Default for TileData {
    fn default() -> Self {
        Self {
            row: 0,
            row7: 0,
            col: 0,
            col7: 0,
            tile_col_start: 0,
            left_partition_ctx: [0; 8],
            left_skip_ctx: [0; 8],
            left_mode_ctx: [0; 16],
            left_y_nnz_ctx: [0; 16],
            left_uv_nnz_ctx: [[0; 16]; 2],
            left_segpred_ctx: [0; 8],
            left_txfm_ctx: [0; 8],
            left_intra_ctx: [0; 8],
            left_comp_ctx: [0; 8],
            left_ref_ctx: [0; 8],
            left_filter_ctx: [0; 8],
            left_mv_ctx: [[Mv::default(); 2]; 16],
            min_mv: Mv::default(),
            max_mv: Mv::default(),
            b: Vp9Block::default(),
            counts: Counts::default(),
            block: [0; 64 * 64 * 2],
            uvblock: [[0; 32 * 32 * 2]; 2],
            eob: [0; 16 * 16],
            uveob: [[0; 8 * 8]; 2],
            dst: [Dst::Frame { plane: 0, off: 0 }; 3],
            y_stride: 0,
            uv_stride: 0,
            tmp_y: [0; 64 * 64 * 2],
            tmp_uv: [[0; 64 * 64 * 2]; 2],
            block_structure: None,
            nb_block_structure: 0,
            error_info: 0,
        }
    }
}

/// `VP9Context` subset read/written by `vp9block.c`.
pub struct Vp9Context {
    pub h: Header,
    pub sb_cols: usize,
    pub sb_rows: usize,
    pub cols: usize,
    pub rows: usize,
    pub ss_h: usize,
    pub ss_v: usize,
    pub bytesperpixel: usize,
    pub bpp: u8,
    pub pass: i32,

    pub prob: Prob,

    // contextual (above) cache
    pub above_partition_ctx: Vec<u8>,
    pub above_mode_ctx: Vec<u8>,
    pub above_y_nnz_ctx: Vec<u8>,
    pub above_uv_nnz_ctx: [Vec<u8>; 2],
    pub above_skip_ctx: Vec<u8>,
    pub above_txfm_ctx: Vec<u8>,
    pub above_segpred_ctx: Vec<u8>,
    pub above_intra_ctx: Vec<u8>,
    pub above_comp_ctx: Vec<u8>,
    pub above_ref_ctx: Vec<u8>,
    pub above_filter_ctx: Vec<u8>,
    pub above_mv_ctx: Vec<[Mv; 2]>,

    // whole-frame caches
    pub seg_map: Vec<u8>,
    pub segmap_ref: Option<Vec<u8>>,
    pub segmap_ref_uses_2pass: bool,
    pub mv: Vec<MvrefPair>,
    pub frame: Vp9Frame,

    pub ops: Box<dyn Vp9BlockOps>,
}

impl Vp9Context {
    /// Allocate a context with the per-column caches sized for the given
    /// frame geometry (`cols`/`rows` in 8-px units, `sb_cols`/`sb_rows`
    /// in 64-px units).
    pub fn new(cols: usize, rows: usize, sb_cols: usize, sb_rows: usize) -> Self {
        let mut ctx = Self {
            h: Header::default(),
            sb_cols,
            sb_rows,
            cols,
            rows,
            ss_h: 0,
            ss_v: 0,
            bytesperpixel: 1,
            bpp: 8,
            pass: 0,
            prob: Prob::default(),
            above_partition_ctx: vec![0; cols],
            above_mode_ctx: vec![0; cols * 2],
            above_y_nnz_ctx: vec![0; sb_cols * 16],
            above_uv_nnz_ctx: [vec![0; sb_cols * 16], vec![0; sb_cols * 16]],
            above_skip_ctx: vec![0; cols],
            above_txfm_ctx: vec![0; cols],
            above_segpred_ctx: vec![0; cols],
            above_intra_ctx: vec![0; cols],
            above_comp_ctx: vec![0; cols],
            above_ref_ctx: vec![0; cols],
            above_filter_ctx: vec![0; cols],
            above_mv_ctx: vec![[Mv::default(); 2]; cols * 2],
            seg_map: vec![0; 64 * sb_cols * sb_rows],
            segmap_ref: None,
            segmap_ref_uses_2pass: false,
            mv: vec![MvrefPair::default(); sb_cols * 8 * sb_rows * 8],
            frame: Vp9Frame::default(),
            ops: Box::new(NoopOps),
        };
        ctx.set_ss(1, 1);
        ctx
    }

    /// Resize the subsampled chroma above-caches after changing `ss_h`.
    pub fn set_ss(&mut self, ss_h: usize, ss_v: usize) {
        self.ss_h = ss_h;
        self.ss_v = ss_v;
        let n = self.sb_cols * 16 >> ss_h;
        self.above_uv_nnz_ctx = [vec![0; n], vec![0; n]];
    }
}

// ============================================================================
// Boolean arithmetic decoder (vpx_rac.h / vp89_rac.h)
// ============================================================================

/// `ff_vpx_norm_shift[256]`: `8 - bit_length(high)` (0 for high == 0).
const VPX_NORM_SHIFT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        // 8 - bit_length(i) == leading_zeros(i as u32) - 24 for 1 <= i < 256
        t[i] = ((i as u32).leading_zeros() - 24) as u8;
        i += 1;
    }
    t
};

/// `VPXRangeCoder` (vpx_rac.h).  `bits` is stored negated exactly like
/// upstream.  `buffer`/`end` are absolute offsets into `data` (the whole
/// partition): upstream's `end` only gates refills, a 16-bit refill may
/// still read the byte at `end` (next partition / packet padding).
pub struct VpxRangeCoder<'a> {
    pub high: i32,
    pub bits: i32,
    pub buffer: usize,
    pub end: usize,
    pub code_word: u32,
    pub end_reached: i32,
    data: &'a [u8],
}

impl<'a> VpxRangeCoder<'a> {
    /// `ff_vpx_init_range_decoder` on `data[start..start + len]`.
    pub fn new(data: &'a [u8], start: usize, len: usize) -> Result<Self, i32> {
        if len < 1 {
            return Err(-1); // AVERROR_INVALIDDATA
        }
        let mut word = 0u32;
        for i in 0..3 {
            word = (word << 8) | u32::from(data.get(start + i).copied().unwrap_or(0));
        }
        Ok(Self {
            high: 255,
            bits: -16,
            buffer: start + 3,
            end: start + len,
            code_word: word,
            end_reached: 0,
            data,
        })
    }

    /// `vpx_rac_is_end`.
    pub fn is_end(&mut self) -> bool {
        if self.end <= self.buffer && self.bits >= 0 {
            self.end_reached += 1;
        }
        self.end_reached > 10
    }

    /// `vpx_rac_renorm`.
    pub fn renorm(&mut self) -> u32 {
        let shift = i32::from(VPX_NORM_SHIFT[self.high as usize]);
        let mut bits = self.bits;
        let mut code_word = self.code_word;

        self.high <<= shift;
        code_word <<= shift;
        bits += shift;
        if bits >= 0 && self.buffer < self.end {
            let hi = u32::from(self.data[self.buffer]);
            let lo = u32::from(self.data.get(self.buffer + 1).copied().unwrap_or(0));
            let word = (hi << 8) | lo;
            code_word |= word.wrapping_shl(bits as u32);
            bits -= 16;
            self.buffer += 2;
        }
        self.bits = bits;
        self.code_word = code_word;
        code_word
    }

    /// `vpx_rac_get_prob`.
    pub fn get_prob(&mut self, prob: u8) -> i32 {
        let code_word = self.renorm();
        let low = 1 + (((self.high - 1) * i32::from(prob)) >> 8);
        let low_shift = (low as u32) << 16;
        let bit = i32::from(code_word >= low_shift);
        if bit != 0 {
            self.high -= low;
            self.code_word = code_word - low_shift;
        } else {
            self.high = low;
            self.code_word = code_word;
        }
        bit
    }

    /// `vpx_rac_get_prob_branchy`.
    pub fn get_prob_branchy(&mut self, prob: u8) -> i32 {
        let code_word = self.renorm();
        let low = 1 + (((self.high - 1) * i32::from(prob)) >> 8);
        let low_shift = (low as u32) << 16;
        if code_word >= low_shift {
            self.high -= low;
            self.code_word = code_word - low_shift;
            return 1;
        }
        self.high = low;
        self.code_word = code_word;
        0
    }

    /// `vpx_rac_get` (equiprobable).
    pub fn get(&mut self) -> i32 {
        let code_word = self.renorm();
        let low = (self.high + 1) >> 1;
        let low_shift = (low as u32) << 16;
        let bit = code_word >= low_shift;
        if bit {
            self.high -= low;
            self.code_word = code_word - low_shift;
        } else {
            self.high = low;
            self.code_word = code_word;
        }
        i32::from(bit)
    }

    /// `vp89_rac_get`.
    pub fn get_bool(&mut self) -> i32 {
        self.get_prob(128)
    }

    /// `vp89_rac_get_uint`.
    pub fn get_uint(&mut self, bits: u32) -> i32 {
        let mut value = 0i32;
        for _ in 0..bits {
            value = (value << 1) | self.get_bool();
        }
        value
    }

    /// `vp89_rac_get_tree`.
    pub fn get_tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> i32 {
        let mut i = 0i32;
        loop {
            i = i32::from(tree[i as usize][self.get_prob(probs[i as usize]) as usize]);
            if i <= 0 {
                return -i;
            }
        }
    }
}

// ============================================================================
// Small / local tables (vp9block.c + vp9data.c)
// ============================================================================

/// `max_tx_for_bl_bp[N_BS_SIZES]` (vp9block.c decode_mode).
const MAX_TX_FOR_BL_BP: [usize; N_BS_SIZES] = [
    TX_32X32, TX_32X32, TX_32X32, TX_32X32, TX_16X16, TX_16X16, TX_16X16, TX_8X8, TX_8X8, TX_8X8,
    TX_4X4, TX_4X4, TX_4X4,
];

/// `left_ctx[N_BS_SIZES]` (vp9block.c decode_mode).
const LEFT_CTX: [u8; N_BS_SIZES] =
    [0x0, 0x8, 0x0, 0x8, 0xc, 0x8, 0xc, 0xe, 0xc, 0xe, 0xf, 0xe, 0xf];
/// `above_ctx[N_BS_SIZES]` (vp9block.c decode_mode).
const ABOVE_CTX: [u8; N_BS_SIZES] =
    [0x0, 0x0, 0x8, 0x8, 0x8, 0xc, 0xc, 0xc, 0xe, 0xe, 0xe, 0xf, 0xf];

/// `inter_mode_ctx_lut[14][14]` (vp9block.c decode_mode).
const INTER_MODE_CTX_LUT: [[usize; 14]; 14] = [
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 1, 3],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 1, 3],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 0, 3],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 4],
];

/// `size_group[10]` (vp9block.c decode_mode).
const SIZE_GROUP: [usize; 10] = [3, 3, 3, 3, 2, 2, 2, 1, 1, 1];
/// `off[10]` (vp9block.c decode_mode, sub-8x8 mode context offset).
const MV_CTX_OFF: [usize; 10] = [3, 0, 0, 1, 0, 0, 0, 0, 0, 0];

/// `band_counts[4][8]` (vp9block.c decode_coeffs).
const BAND_COUNTS: [[i16; 8]; 4] = [
    [1, 2, 3, 4, 3, 16 - 13, 0, 0],
    [1, 2, 3, 4, 11, 64 - 21, 0, 0],
    [1, 2, 3, 4, 11, 256 - 21, 0, 0],
    [1, 2, 3, 4, 11, 1024 - 21, 0, 0],
];

/// `ff_vp9_filter_lut[3]`: filter_id -> FilterMode.
const FILTER_LUT: [usize; 3] = [FILTER_8TAP_REGULAR, FILTER_8TAP_SMOOTH, FILTER_8TAP_SHARP];

/// `setctx_2d`: fill a `w` x `h` rectangle (row `stride`) with `v`.
pub fn setctx_2d(ptr: &mut [u8], stride: usize, w: usize, h: usize, v: u8) {
    for y in 0..h {
        ptr[y * stride..y * stride + w].fill(v);
    }
}

// ============================================================================
// Coefficient token decoding (vp9block.c decode_coeffs_b_generic)
// ============================================================================

/// `decode_coeffs_b_generic`.  Decodes one transform block of coefficient
/// tokens.  `coef` is the (i16) coefficient buffer; for 16-bpp streams each
/// coefficient is a 32-bit value stored as two i16 (AV_WN32A).  Returns the
/// number of coefficients decoded (the C `i`, i.e. the EOB position).
#[allow(clippy::too_many_arguments)]
pub fn decode_coeffs_b_generic(
    c: &mut VpxRangeCoder,
    coef: &mut [i16],
    n_coeffs: usize,
    is_tx32x32: bool,
    is8bitsperpixel: bool,
    bpp: u8,
    p: &[[[u8; 11]; 6]; 6],
    nnz_in: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 8],
    qmul: &[i16; 2],
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
) -> usize {
    let mut i = 0usize;
    let mut band = 0usize;
    let mut band_left = i32::from(band_counts[0]);
    let mut nnz = nnz_in;
    let mut tp: &[u8; 11] = &p[0][nnz];
    let mut cache = [0u8; 1024];

    'outer: loop {
        let val = c.get_prob_branchy(tp[0]); // eob
        eob[band.min(5)][nnz][val as usize] += 1;
        if val == 0 {
            break;
        }

        'skip: loop {
            if c.get_prob_branchy(tp[1]) == 0 {
                // zero
                cnt[band.min(5)][nnz][0] += 1;
                band_left -= 1;
                if band_left == 0 {
                    band += 1;
                    band_left = i32::from(band_counts.get(band).copied().unwrap_or(0));
                }
                cache[scan[i] as usize] = 0;
                nnz = (1
                    + usize::from(cache[nb[i][0] as usize])
                    + usize::from(cache[nb[i][1] as usize]))
                    >> 1;
                tp = &p[band.min(5)][nnz];
                i += 1;
                if i == n_coeffs {
                    break 'outer; // invalid input; blocks should end with EOB
                }
                continue 'skip;
            }

            let rc = scan[i] as usize;
            let val: i32;
            if c.get_prob_branchy(tp[2]) == 0 {
                // one
                cnt[band.min(5)][nnz][1] += 1;
                val = 1;
                cache[rc] = 1;
            } else {
                cnt[band.min(5)][nnz][2] += 1;
                if c.get_prob_branchy(tp[3]) == 0 {
                    // 2, 3, 4
                    if c.get_prob_branchy(tp[4]) == 0 {
                        val = 2;
                        cache[rc] = 2;
                    } else {
                        val = 3 + c.get_prob(tp[5]);
                        cache[rc] = 3;
                    }
                } else if c.get_prob_branchy(tp[6]) == 0 {
                    // cat1/2
                    cache[rc] = 4;
                    if c.get_prob_branchy(tp[7]) == 0 {
                        val = c.get_prob(159) + 5;
                    } else {
                        val = (c.get_prob(165) << 1) + 7 + c.get_prob(145);
                    }
                } else {
                    // cat 3-6
                    cache[rc] = 5;
                    if c.get_prob_branchy(tp[8]) == 0 {
                        if c.get_prob_branchy(tp[9]) == 0 {
                            val = 11
                                + (c.get_prob(173) << 2)
                                + (c.get_prob(148) << 1)
                                + c.get_prob(140);
                        } else {
                            val = 19
                                + (c.get_prob(176) << 3)
                                + (c.get_prob(155) << 2)
                                + (c.get_prob(140) << 1)
                                + c.get_prob(135);
                        }
                    } else if c.get_prob_branchy(tp[10]) == 0 {
                        val = (c.get_prob(180) << 4)
                            + 35
                            + (c.get_prob(157) << 3)
                            + (c.get_prob(141) << 2)
                            + (c.get_prob(134) << 1)
                            + c.get_prob(130);
                    } else {
                        let mut v = 67;
                        if !is8bitsperpixel {
                            if bpp == 12 {
                                v += c.get_prob(255) << 17;
                                v += c.get_prob(255) << 16;
                            }
                            v += c.get_prob(255) << 15;
                            v += c.get_prob(255) << 14;
                        }
                        v += c.get_prob(254) << 13;
                        v += c.get_prob(254) << 12;
                        v += c.get_prob(254) << 11;
                        v += c.get_prob(252) << 10;
                        v += c.get_prob(249) << 9;
                        v += c.get_prob(243) << 8;
                        v += c.get_prob(230) << 7;
                        v += c.get_prob(196) << 6;
                        v += c.get_prob(177) << 5;
                        v += c.get_prob(153) << 4;
                        v += c.get_prob(140) << 3;
                        v += c.get_prob(133) << 2;
                        v += c.get_prob(130) << 1;
                        v += c.get_prob(129);
                        val = v;
                    }
                }
            }

            band_left -= 1;
            if band_left == 0 {
                band += 1;
                band_left = i32::from(band_counts.get(band).copied().unwrap_or(0));
            }
            let sign = c.get_bool() != 0;
            let sv = if sign { -val } else { val };
            let qm = i32::from(qmul[usize::from(i > 0)]);
            // STORE_COEF: is_tx32x32 halves the (unsigned) product.
            let v: i32 = if is_tx32x32 {
                ((sv as u32).wrapping_mul(qm as u32) as i32) / 2
            } else {
                sv.wrapping_mul(qm)
            };
            if is8bitsperpixel {
                coef[rc] = v as i16;
            } else {
                // AV_WN32A(&c[i * 2], v)
                let u = v as u32;
                coef[rc * 2] = (u & 0xffff) as u16 as i16;
                coef[rc * 2 + 1] = (u >> 16) as u16 as i16;
            }
            nnz = (1
                + usize::from(cache[nb[i][0] as usize])
                + usize::from(cache[nb[i][1] as usize]))
                >> 1;
            tp = &p[band.min(5)][nnz];
            i += 1;
            if i >= n_coeffs {
                break 'outer;
            }
            continue 'outer;
        }
    }
    i
}

/// `decode_coeffs_b_8bpp` (8-bit, non-32x32).
#[allow(clippy::too_many_arguments)]
pub fn decode_coeffs_b_8bpp(
    c: &mut VpxRangeCoder,
    coef: &mut [i16],
    n_coeffs: usize,
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
    p: &[[[u8; 11]; 6]; 6],
    nnz: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 8],
    qmul: &[i16; 2],
) -> usize {
    decode_coeffs_b_generic(
        c, coef, n_coeffs, false, true, 8, p, nnz, scan, nb, band_counts, qmul, cnt, eob,
    )
}

/// `decode_coeffs_b32_8bpp` (8-bit, 32x32).
#[allow(clippy::too_many_arguments)]
pub fn decode_coeffs_b32_8bpp(
    c: &mut VpxRangeCoder,
    coef: &mut [i16],
    n_coeffs: usize,
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
    p: &[[[u8; 11]; 6]; 6],
    nnz: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 8],
    qmul: &[i16; 2],
) -> usize {
    decode_coeffs_b_generic(
        c, coef, n_coeffs, true, true, 8, p, nnz, scan, nb, band_counts, qmul, cnt, eob,
    )
}

/// `decode_coeffs_b_16bpp` (high bit depth, non-32x32).
#[allow(clippy::too_many_arguments)]
pub fn decode_coeffs_b_16bpp(
    c: &mut VpxRangeCoder,
    bpp: u8,
    coef: &mut [i16],
    n_coeffs: usize,
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
    p: &[[[u8; 11]; 6]; 6],
    nnz: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 8],
    qmul: &[i16; 2],
) -> usize {
    decode_coeffs_b_generic(
        c, coef, n_coeffs, false, false, bpp, p, nnz, scan, nb, band_counts, qmul, cnt, eob,
    )
}

/// `decode_coeffs_b32_16bpp` (high bit depth, 32x32).
#[allow(clippy::too_many_arguments)]
pub fn decode_coeffs_b32_16bpp(
    c: &mut VpxRangeCoder,
    bpp: u8,
    coef: &mut [i16],
    n_coeffs: usize,
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
    p: &[[[u8; 11]; 6]; 6],
    nnz: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 8],
    qmul: &[i16; 2],
) -> usize {
    decode_coeffs_b_generic(
        c, coef, n_coeffs, true, false, bpp, p, nnz, scan, nb, band_counts, qmul, cnt, eob,
    )
}

// ============================================================================
// Mode info parsing (vp9block.c decode_mode)
// ============================================================================

/// `decode_mode` (vp9block.c).  Parses segmentation, skip, intra/inter,
/// transform size, prediction modes, reference frames, MVs and the
/// interpolation filter for one block, then updates the above/left
/// context caches.  `b` is `td.b` (a local copy written back at the end,
/// matching the C `VP9Block *b = td->b` aliasing).
pub fn decode_mode(ctx: &mut Vp9Context, c: &mut VpxRangeCoder, td: &mut TileData) {
    let mut b = td.b;
    let row = td.row;
    let col = td.col;
    let row7 = td.row7;
    let max_tx = MAX_TX_FOR_BL_BP[b.bs];
    let bw4 = usize::from(BWH_TAB[1][b.bs][0]);
    let w4 = (ctx.cols - col).min(bw4);
    let bh4 = usize::from(BWH_TAB[1][b.bs][1]);
    let h4 = (ctx.rows - row).min(bh4);
    let have_a = row > 0;
    let have_l = col > td.tile_col_start;

    // ---- segment id ----
    if !ctx.h.segmentation.enabled {
        b.seg_id = 0;
    } else if ctx.h.keyframe || ctx.h.intraonly {
        b.seg_id = if !ctx.h.segmentation.update_map {
            0
        } else {
            c.get_tree(&SEGMENTATION_TREE, &ctx.h.segmentation.prob) as u8
        };
    } else if !ctx.h.segmentation.update_map
        || (ctx.h.segmentation.temporal
            && c.get_prob_branchy(
                ctx.h.segmentation.pred_prob
                    [ctx.above_segpred_ctx[col] as usize + td.left_segpred_ctx[row7] as usize],
            ) != 0)
    {
        // temporal / error-resilient prediction from the previous segment map
        if !ctx.h.errorres {
            if let Some(refsegmap) = &ctx.segmap_ref {
                let mut pred = 8u8;
                for yy in 0..h4 {
                    let idx_base = (yy + row) * 8 * ctx.sb_cols + col;
                    for xx in 0..w4 {
                        pred = pred.min(refsegmap.get(idx_base + xx).copied().unwrap_or(0));
                    }
                }
                // av_assert1(pred < 8)
                b.seg_id = pred;
            } else {
                b.seg_id = 0;
            }
        } else {
            b.seg_id = 0;
        }
        ctx.above_segpred_ctx[col..col + w4].fill(1);
        td.left_segpred_ctx[row7..row7 + h4].fill(1);
    } else {
        b.seg_id = c.get_tree(&SEGMENTATION_TREE, &ctx.h.segmentation.prob) as u8;
        ctx.above_segpred_ctx[col..col + w4].fill(0);
        td.left_segpred_ctx[row7..row7 + h4].fill(0);
    }
    if ctx.h.segmentation.enabled
        && (ctx.h.segmentation.update_map || ctx.h.keyframe || ctx.h.intraonly)
    {
        // setctx_2d(&s->s.frames[CUR_FRAME].segmentation_map[...], bw4, bh4, ...)
        let off = row * 8 * ctx.sb_cols + col;
        setctx_2d(&mut ctx.seg_map[off..], 8 * ctx.sb_cols, bw4, bh4, b.seg_id);
    }

    // ---- skip flag ----
    b.skip = u8::from(
        ctx.h.segmentation.enabled && ctx.h.segmentation.feat[b.seg_id as usize].skip_enabled,
    );
    if b.skip == 0 {
        let cc = usize::from(td.left_skip_ctx[row7] + ctx.above_skip_ctx[col]);
        b.skip = c.get_prob(ctx.prob.p.skip[cc]) as u8;
        td.counts.skip[cc][b.skip as usize] += 1;
    }

    // ---- intra/inter ----
    if ctx.h.keyframe || ctx.h.intraonly {
        b.intra = 1;
    } else if ctx.h.segmentation.enabled && ctx.h.segmentation.feat[b.seg_id as usize].ref_enabled
    {
        b.intra = u8::from(ctx.h.segmentation.feat[b.seg_id as usize].ref_val == 0);
    } else {
        let cc: usize = if have_a && have_l {
            let mut cc = usize::from(ctx.above_intra_ctx[col] + td.left_intra_ctx[row7]);
            cc += usize::from(cc == 2);
            cc
        } else if have_a {
            2 * usize::from(ctx.above_intra_ctx[col])
        } else if have_l {
            2 * usize::from(td.left_intra_ctx[row7])
        } else {
            0
        };
        let bit = c.get_prob(ctx.prob.p.intra[cc]);
        td.counts.intra[cc][bit as usize] += 1;
        b.intra = u8::from(bit == 0);
    }

    // ---- transform size ----
    if (b.intra != 0 || b.skip == 0) && ctx.h.txfmmode == TX_SWITCHABLE {
        let cc: usize = if have_a {
            if have_l {
                let v = (if ctx.above_skip_ctx[col] != 0 {
                    max_tx as i32
                } else {
                    i32::from(ctx.above_txfm_ctx[col])
                }) + (if td.left_skip_ctx[row7] != 0 {
                    max_tx as i32
                } else {
                    i32::from(td.left_txfm_ctx[row7])
                });
                usize::from(v > max_tx as i32)
            } else if ctx.above_skip_ctx[col] != 0 {
                1
            } else {
                usize::from(i32::from(ctx.above_txfm_ctx[col]) * 2 > max_tx as i32)
            }
        } else if have_l {
            if td.left_skip_ctx[row7] != 0 {
                1
            } else {
                usize::from(i32::from(td.left_txfm_ctx[row7]) * 2 > max_tx as i32)
            }
        } else {
            1
        };
        match max_tx {
            TX_32X32 => {
                b.tx = c.get_prob(ctx.prob.p.tx32p[cc][0]) as usize;
                if b.tx != 0 {
                    b.tx += c.get_prob(ctx.prob.p.tx32p[cc][1]) as usize;
                    if b.tx == 2 {
                        b.tx += c.get_prob(ctx.prob.p.tx32p[cc][2]) as usize;
                    }
                }
                td.counts.tx32p[cc][b.tx] += 1;
            }
            TX_16X16 => {
                b.tx = c.get_prob(ctx.prob.p.tx16p[cc][0]) as usize;
                if b.tx != 0 {
                    b.tx += c.get_prob(ctx.prob.p.tx16p[cc][1]) as usize;
                }
                td.counts.tx16p[cc][b.tx] += 1;
            }
            TX_8X8 => {
                b.tx = c.get_prob(ctx.prob.p.tx8p[cc]) as usize;
                td.counts.tx8p[cc][b.tx] += 1;
            }
            _ => {
                b.tx = TX_4X4;
            }
        }
    } else {
        b.tx = max_tx.min(ctx.h.txfmmode);
    }

    // ---- prediction modes ----
    let mut filter_id = 0usize;
    if ctx.h.keyframe || ctx.h.intraonly {
        let a_off = col * 2;
        let l_off = row7 * 2;
        b.comp = 0;
        if b.bs > BS_8x8 {
            b.mode[0] = c.get_tree(
                &INTRAMODE_TREE,
                &DEFAULT_KF_YMODE_PROBS[ctx.above_mode_ctx[a_off] as usize]
                    [td.left_mode_ctx[l_off] as usize],
            ) as u8;
            ctx.above_mode_ctx[a_off] = b.mode[0];
            if b.bs != BS_8x4 {
                b.mode[1] = c.get_tree(
                    &INTRAMODE_TREE,
                    &DEFAULT_KF_YMODE_PROBS[ctx.above_mode_ctx[a_off + 1] as usize]
                        [b.mode[0] as usize],
                ) as u8;
                td.left_mode_ctx[l_off] = b.mode[1];
                ctx.above_mode_ctx[a_off + 1] = b.mode[1];
            } else {
                td.left_mode_ctx[l_off] = b.mode[0];
                ctx.above_mode_ctx[a_off + 1] = b.mode[0];
                b.mode[1] = b.mode[0];
            }
            if b.bs != BS_4x8 {
                b.mode[2] = c.get_tree(
                    &INTRAMODE_TREE,
                    &DEFAULT_KF_YMODE_PROBS[ctx.above_mode_ctx[a_off] as usize]
                        [td.left_mode_ctx[l_off + 1] as usize],
                ) as u8;
                ctx.above_mode_ctx[a_off] = b.mode[2];
                if b.bs != BS_8x4 {
                    b.mode[3] = c.get_tree(
                        &INTRAMODE_TREE,
                        &DEFAULT_KF_YMODE_PROBS[ctx.above_mode_ctx[a_off + 1] as usize]
                            [b.mode[2] as usize],
                    ) as u8;
                    td.left_mode_ctx[l_off + 1] = b.mode[3];
                    ctx.above_mode_ctx[a_off + 1] = b.mode[3];
                } else {
                    td.left_mode_ctx[l_off + 1] = b.mode[2];
                    ctx.above_mode_ctx[a_off + 1] = b.mode[2];
                    b.mode[3] = b.mode[2];
                }
            } else {
                b.mode[2] = b.mode[0];
                td.left_mode_ctx[l_off + 1] = b.mode[1];
                ctx.above_mode_ctx[a_off + 1] = b.mode[1];
                b.mode[3] = b.mode[1];
            }
        } else {
            b.mode[0] = c.get_tree(
                &INTRAMODE_TREE,
                &DEFAULT_KF_YMODE_PROBS[ctx.above_mode_ctx[a_off] as usize]
                    [td.left_mode_ctx[l_off] as usize],
            ) as u8;
            b.mode[3] = b.mode[0];
            b.mode[2] = b.mode[0];
            b.mode[1] = b.mode[0];
            let bw = usize::from(BWH_TAB[0][b.bs][0]);
            let bh = usize::from(BWH_TAB[0][b.bs][1]);
            ctx.above_mode_ctx[a_off..a_off + bw].fill(b.mode[0]);
            td.left_mode_ctx[l_off..l_off + bh].fill(b.mode[0]);
        }
        b.uvmode = c.get_tree(
            &INTRAMODE_TREE,
            &DEFAULT_KF_UVMODE_PROBS[b.mode[3] as usize],
        ) as u8;
    } else if b.intra != 0 {
        // Intra block inside an inter frame.
        b.comp = 0;
        if b.bs > BS_8x8 {
            b.mode[0] = c.get_tree(&INTRAMODE_TREE, &ctx.prob.p.y_mode[0]) as u8;
            td.counts.y_mode[0][b.mode[0] as usize] += 1;
            if b.bs != BS_8x4 {
                b.mode[1] = c.get_tree(&INTRAMODE_TREE, &ctx.prob.p.y_mode[0]) as u8;
                td.counts.y_mode[0][b.mode[1] as usize] += 1;
            } else {
                b.mode[1] = b.mode[0];
            }
            if b.bs != BS_4x8 {
                b.mode[2] = c.get_tree(&INTRAMODE_TREE, &ctx.prob.p.y_mode[0]) as u8;
                td.counts.y_mode[0][b.mode[2] as usize] += 1;
                if b.bs != BS_8x4 {
                    b.mode[3] = c.get_tree(&INTRAMODE_TREE, &ctx.prob.p.y_mode[0]) as u8;
                    td.counts.y_mode[0][b.mode[3] as usize] += 1;
                } else {
                    b.mode[3] = b.mode[2];
                }
            } else {
                b.mode[2] = b.mode[0];
                b.mode[3] = b.mode[1];
            }
        } else {
            let sz = SIZE_GROUP[b.bs];
            b.mode[0] = c.get_tree(&INTRAMODE_TREE, &ctx.prob.p.y_mode[sz]) as u8;
            b.mode[1] = b.mode[0];
            b.mode[2] = b.mode[0];
            b.mode[3] = b.mode[0];
            td.counts.y_mode[sz][b.mode[3] as usize] += 1;
        }
        b.uvmode = c.get_tree(
            &INTRAMODE_TREE,
            &ctx.prob.p.uv_mode[b.mode[3] as usize],
        ) as u8;
        td.counts.uv_mode[b.mode[3] as usize][b.uvmode as usize] += 1;
    } else {
        // ---- Inter block ----
        if ctx.h.segmentation.enabled && ctx.h.segmentation.feat[b.seg_id as usize].ref_enabled {
            b.comp = 0;
            b.ref_[0] = ctx.h.segmentation.feat[b.seg_id as usize].ref_val - 1;
        } else {
            // comp_pred flag
            if ctx.h.comppredmode != PRED_SWITCHABLE {
                b.comp = u8::from(ctx.h.comppredmode == PRED_COMPREF);
            } else {
                let cc: usize = if have_a {
                    if have_l {
                        if ctx.above_comp_ctx[col] != 0 && td.left_comp_ctx[row7] != 0 {
                            4
                        } else if ctx.above_comp_ctx[col] != 0 {
                            2 + usize::from(
                                td.left_intra_ctx[row7] != 0
                                    || td.left_ref_ctx[row7] == ctx.h.fixcompref,
                            )
                        } else if td.left_comp_ctx[row7] != 0 {
                            2 + usize::from(
                                ctx.above_intra_ctx[col] != 0
                                    || ctx.above_ref_ctx[col] == ctx.h.fixcompref,
                            )
                        } else {
                            usize::from(
                                ((ctx.above_intra_ctx[col] == 0
                                    && ctx.above_ref_ctx[col] == ctx.h.fixcompref) as u8)
                                    ^ ((td.left_intra_ctx[row7] == 0
                                        && td.left_ref_ctx[row7] == ctx.h.fixcompref)
                                        as u8),
                            )
                        }
                    } else if ctx.above_comp_ctx[col] != 0 {
                        3
                    } else {
                        usize::from(
                            ctx.above_intra_ctx[col] == 0
                                && ctx.above_ref_ctx[col] == ctx.h.fixcompref,
                        )
                    }
                } else if have_l {
                    if td.left_comp_ctx[row7] != 0 {
                        3
                    } else {
                        usize::from(
                            td.left_intra_ctx[row7] == 0
                                && td.left_ref_ctx[row7] == ctx.h.fixcompref,
                        )
                    }
                } else {
                    1
                };
                b.comp = c.get_prob(ctx.prob.p.comp[cc]) as u8;
                td.counts.comp[cc][b.comp as usize] += 1;
            }

            if b.comp != 0 {
                // two references
                let fix_idx = ctx.h.signbias[ctx.h.fixcompref as usize] as usize;
                let var_idx = 1 - fix_idx;
                b.ref_[fix_idx] = ctx.h.fixcompref;
                let cc: usize = if have_a {
                    if have_l {
                        if ctx.above_intra_ctx[col] != 0 {
                            if td.left_intra_ctx[row7] != 0 {
                                2
                            } else {
                                1 + 2 * usize::from(td.left_ref_ctx[row7] != ctx.h.varcompref[1])
                            }
                        } else if td.left_intra_ctx[row7] != 0 {
                            1 + 2 * usize::from(ctx.above_ref_ctx[col] != ctx.h.varcompref[1])
                        } else {
                            let refl = td.left_ref_ctx[row7];
                            let refa = ctx.above_ref_ctx[col];
                            if refl == refa && refa == ctx.h.varcompref[1] {
                                0
                            } else if td.left_comp_ctx[row7] == 0 && ctx.above_comp_ctx[col] == 0
                            {
                                if (refa == ctx.h.fixcompref && refl == ctx.h.varcompref[0])
                                    || (refl == ctx.h.fixcompref && refa == ctx.h.varcompref[0])
                                {
                                    4
                                } else if refa == refl {
                                    3
                                } else {
                                    1
                                }
                            } else if td.left_comp_ctx[row7] == 0 {
                                if refa == ctx.h.varcompref[1] && refl != ctx.h.varcompref[1] {
                                    1
                                } else if refl == ctx.h.varcompref[1]
                                    && refa != ctx.h.varcompref[1]
                                {
                                    2
                                } else {
                                    4
                                }
                            } else if ctx.above_comp_ctx[col] == 0 {
                                if refl == ctx.h.varcompref[1] && refa != ctx.h.varcompref[1] {
                                    1
                                } else if refa == ctx.h.varcompref[1]
                                    && refl != ctx.h.varcompref[1]
                                {
                                    2
                                } else {
                                    4
                                }
                            } else if refl == refa {
                                4
                            } else {
                                2
                            }
                        }
                    } else if ctx.above_intra_ctx[col] != 0 {
                        2
                    } else if ctx.above_comp_ctx[col] != 0 {
                        4 * usize::from(ctx.above_ref_ctx[col] != ctx.h.varcompref[1])
                    } else {
                        3 * usize::from(ctx.above_ref_ctx[col] != ctx.h.varcompref[1])
                    }
                } else if have_l {
                    if td.left_intra_ctx[row7] != 0 {
                        2
                    } else if td.left_comp_ctx[row7] != 0 {
                        4 * usize::from(td.left_ref_ctx[row7] != ctx.h.varcompref[1])
                    } else {
                        3 * usize::from(td.left_ref_ctx[row7] != ctx.h.varcompref[1])
                    }
                } else {
                    2
                };
                let bit = c.get_prob(ctx.prob.p.comp_ref[cc]) as usize;
                td.counts.comp_ref[cc][bit] += 1;
                b.ref_[var_idx] = ctx.h.varcompref[bit];
            } else {
                // single reference
                let cc: usize;
                if have_a && ctx.above_intra_ctx[col] == 0 {
                    if have_l && td.left_intra_ctx[row7] == 0 {
                        if td.left_comp_ctx[row7] != 0 {
                            if ctx.above_comp_ctx[col] != 0 {
                                cc = 1 + usize::from(
                                    ctx.h.fixcompref == 0
                                        || td.left_ref_ctx[row7] == 0
                                        || ctx.above_ref_ctx[col] == 0,
                                );
                            } else {
                                cc = 3 * usize::from(ctx.above_ref_ctx[col] == 0)
                                    + usize::from(
                                        ctx.h.fixcompref == 0 || td.left_ref_ctx[row7] == 0,
                                    );
                            }
                        } else if ctx.above_comp_ctx[col] != 0 {
                            cc = 3 * usize::from(td.left_ref_ctx[row7] == 0)
                                + usize::from(
                                    ctx.h.fixcompref == 0 || ctx.above_ref_ctx[col] == 0,
                                );
                        } else {
                            cc = 2 * usize::from(td.left_ref_ctx[row7] == 0)
                                + 2 * usize::from(ctx.above_ref_ctx[col] == 0);
                        }
                    } else if ctx.above_intra_ctx[col] != 0 {
                        cc = 2;
                    } else if ctx.above_comp_ctx[col] != 0 {
                        cc = 1 + usize::from(
                            ctx.h.fixcompref == 0 || ctx.above_ref_ctx[col] == 0,
                        );
                    } else {
                        cc = 4 * usize::from(ctx.above_ref_ctx[col] == 0);
                    }
                } else if have_l && td.left_intra_ctx[row7] == 0 {
                    if td.left_intra_ctx[row7] != 0 {
                        cc = 2;
                    } else if td.left_comp_ctx[row7] != 0 {
                        cc = 1 + usize::from(
                            ctx.h.fixcompref == 0 || td.left_ref_ctx[row7] == 0,
                        );
                    } else {
                        cc = 4 * usize::from(td.left_ref_ctx[row7] == 0);
                    }
                } else {
                    cc = 2;
                }
                let bit = c.get_prob(ctx.prob.p.single_ref[cc][0]);
                td.counts.single_ref[cc][0][bit as usize] += 1;
                if bit == 0 {
                    b.ref_[0] = 0;
                } else {
                    // second single-ref bit
                    let cc: usize = if have_a {
                        if have_l {
                            if td.left_intra_ctx[row7] != 0 {
                                if ctx.above_intra_ctx[col] != 0 {
                                    2
                                } else if ctx.above_comp_ctx[col] != 0 {
                                    1 + 2 * usize::from(
                                        ctx.h.fixcompref == 1 || ctx.above_ref_ctx[col] == 1,
                                    )
                                } else if ctx.above_ref_ctx[col] == 0 {
                                    3
                                } else {
                                    4 * usize::from(ctx.above_ref_ctx[col] == 1)
                                }
                            } else if ctx.above_intra_ctx[col] != 0 {
                                if td.left_intra_ctx[row7] != 0 {
                                    2
                                } else if td.left_comp_ctx[row7] != 0 {
                                    1 + 2 * usize::from(
                                        ctx.h.fixcompref == 1 || td.left_ref_ctx[row7] == 1,
                                    )
                                } else if td.left_ref_ctx[row7] == 0 {
                                    3
                                } else {
                                    4 * usize::from(td.left_ref_ctx[row7] == 1)
                                }
                            } else if ctx.above_comp_ctx[col] != 0 {
                                if td.left_comp_ctx[row7] != 0 {
                                    if td.left_ref_ctx[row7] == ctx.above_ref_ctx[col] {
                                        3 * usize::from(
                                            ctx.h.fixcompref == 1 || td.left_ref_ctx[row7] == 1,
                                        )
                                    } else {
                                        2
                                    }
                                } else if td.left_ref_ctx[row7] == 0 {
                                    1 + 2 * usize::from(
                                        ctx.h.fixcompref == 1 || ctx.above_ref_ctx[col] == 1,
                                    )
                                } else {
                                    3 * usize::from(td.left_ref_ctx[row7] == 1)
                                        + usize::from(
                                            ctx.h.fixcompref == 1 || ctx.above_ref_ctx[col] == 1,
                                        )
                                }
                            } else if td.left_comp_ctx[row7] != 0 {
                                if ctx.above_ref_ctx[col] == 0 {
                                    1 + 2 * usize::from(
                                        ctx.h.fixcompref == 1 || td.left_ref_ctx[row7] == 1,
                                    )
                                } else {
                                    3 * usize::from(ctx.above_ref_ctx[col] == 1)
                                        + usize::from(
                                            ctx.h.fixcompref == 1 || td.left_ref_ctx[row7] == 1,
                                        )
                                }
                            } else if ctx.above_ref_ctx[col] == 0 {
                                if td.left_ref_ctx[row7] == 0 {
                                    3
                                } else {
                                    4 * usize::from(td.left_ref_ctx[row7] == 1)
                                }
                            } else if td.left_ref_ctx[row7] == 0 {
                                4 * usize::from(ctx.above_ref_ctx[col] == 1)
                            } else {
                                2 * usize::from(td.left_ref_ctx[row7] == 1)
                                    + 2 * usize::from(ctx.above_ref_ctx[col] == 1)
                            }
                        } else if ctx.above_intra_ctx[col] != 0
                            || (ctx.above_comp_ctx[col] == 0 && ctx.above_ref_ctx[col] == 0)
                        {
                            2
                        } else if ctx.above_comp_ctx[col] != 0 {
                            3 * usize::from(
                                ctx.h.fixcompref == 1 || ctx.above_ref_ctx[col] == 1,
                            )
                        } else {
                            4 * usize::from(ctx.above_ref_ctx[col] == 1)
                        }
                    } else if have_l {
                        if td.left_intra_ctx[row7] != 0
                            || (td.left_comp_ctx[row7] == 0 && td.left_ref_ctx[row7] == 0)
                        {
                            2
                        } else if td.left_comp_ctx[row7] != 0 {
                            3 * usize::from(
                                ctx.h.fixcompref == 1 || td.left_ref_ctx[row7] == 1,
                            )
                        } else {
                            4 * usize::from(td.left_ref_ctx[row7] == 1)
                        }
                    } else {
                        2
                    };
                    let bit = c.get_prob(ctx.prob.p.single_ref[cc][1]);
                    td.counts.single_ref[cc][1][bit as usize] += 1;
                    b.ref_[0] = 1 + bit as u8;
                }
            }

            // mode for sub-8x8 blocks
            if b.bs <= BS_8x8 {
                if ctx.h.segmentation.enabled
                    && ctx.h.segmentation.feat[b.seg_id as usize].skip_enabled
                {
                    b.mode = [ZEROMV; 4];
                } else {
                    let cc = INTER_MODE_CTX_LUT
                        [ctx.above_mode_ctx[col + MV_CTX_OFF[b.bs]] as usize]
                        [td.left_mode_ctx[row7 + MV_CTX_OFF[b.bs]] as usize];
                    b.mode[0] = c.get_tree(&INTER_MODE_TREE, &ctx.prob.p.mv_mode[cc]) as u8;
                    td.counts.mv_mode[cc][b.mode[0] as usize - 10] += 1;
                    b.mode[1] = b.mode[0];
                    b.mode[2] = b.mode[0];
                    b.mode[3] = b.mode[0];
                }
            }

            // filter
            if ctx.h.filtermode == FILTER_SWITCHABLE {
                let cc: usize = if have_a && ctx.above_mode_ctx[col] as u8 >= NEARESTMV {
                    if have_l && td.left_mode_ctx[row7] as u8 >= NEARESTMV {
                        if ctx.above_filter_ctx[col] == td.left_filter_ctx[row7] {
                            td.left_filter_ctx[row7] as usize
                        } else {
                            3
                        }
                    } else {
                        ctx.above_filter_ctx[col] as usize
                    }
                } else if have_l && td.left_mode_ctx[row7] as u8 >= NEARESTMV {
                    td.left_filter_ctx[row7] as usize
                } else {
                    3
                };
                filter_id = c.get_tree(&FILTER_TREE, &ctx.prob.p.filter[cc]) as usize;
                td.counts.filter[cc][filter_id] += 1;
                b.filter = FILTER_LUT[filter_id];
            } else {
                b.filter = ctx.h.filtermode;
            }

            // modes and MVs for blocks >= 8x8
            if b.bs > BS_8x8 {
                let cc = INTER_MODE_CTX_LUT[ctx.above_mode_ctx[col] as usize]
                    [td.left_mode_ctx[row7] as usize];
                b.mode[0] = c.get_tree(&INTER_MODE_TREE, &ctx.prob.p.mv_mode[cc]) as u8;
                td.counts.mv_mode[cc][b.mode[0] as usize - 10] += 1;
                td.b = b;
                ctx.ops
                    .as_mut()
                    .fill_mv(c, td, &mut b.mv[0], b.mode[0], 0);
                if b.bs != BS_8x4 {
                    b.mode[1] = c.get_tree(&INTER_MODE_TREE, &ctx.prob.p.mv_mode[cc]) as u8;
                    td.counts.mv_mode[cc][b.mode[1] as usize - 10] += 1;
                    td.b = b;
                    ctx.ops
                        .as_mut()
                        .fill_mv(c, td, &mut b.mv[1], b.mode[1], 1);
                } else {
                    b.mode[1] = b.mode[0];
                    b.mv[1] = b.mv[0];
                }
                if b.bs != BS_4x8 {
                    b.mode[2] = c.get_tree(&INTER_MODE_TREE, &ctx.prob.p.mv_mode[cc]) as u8;
                    td.counts.mv_mode[cc][b.mode[2] as usize - 10] += 1;
                    td.b = b;
                    ctx.ops
                        .as_mut()
                        .fill_mv(c, td, &mut b.mv[2], b.mode[2], 2);
                    if b.bs != BS_8x4 {
                        b.mode[3] = c.get_tree(&INTER_MODE_TREE, &ctx.prob.p.mv_mode[cc]) as u8;
                        td.counts.mv_mode[cc][b.mode[3] as usize - 10] += 1;
                        td.b = b;
                        ctx.ops
                            .as_mut()
                            .fill_mv(c, td, &mut b.mv[3], b.mode[3], 3);
                    } else {
                        b.mode[3] = b.mode[2];
                        b.mv[3] = b.mv[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    b.mv[2] = b.mv[0];
                    b.mode[3] = b.mode[1];
                    b.mv[3] = b.mv[1];
                }
            } else {
                td.b = b;
                ctx.ops
                    .as_mut()
                    .fill_mv(c, td, &mut b.mv[0], b.mode[0], -1); // sb = -1
                b.mv[1] = b.mv[0];
                b.mv[2] = b.mv[0];
                b.mv[3] = b.mv[0];
            }
        }
    }

    // ---- update above/left contexts (SET_CTXS) ----
    for i in 0..bw4 {
        ctx.above_skip_ctx[col + i] = b.skip;
        ctx.above_txfm_ctx[col + i] = b.tx as u8;
        ctx.above_partition_ctx[col + i] = ABOVE_CTX[b.bs];
    }
    for i in 0..bh4 {
        td.left_skip_ctx[row7 + i] = b.skip;
        td.left_txfm_ctx[row7 + i] = b.tx as u8;
        td.left_partition_ctx[row7 + i] = LEFT_CTX[b.bs];
    }

    if !ctx.h.keyframe && !ctx.h.intraonly {
        let vref = b.ref_[if b.comp != 0 {
            ctx.h.signbias[ctx.h.varcompref[0] as usize] as usize
        } else {
            0
        }];
        for i in 0..bw4 {
            ctx.above_intra_ctx[col + i] = b.intra;
            ctx.above_comp_ctx[col + i] = b.comp;
            ctx.above_mode_ctx[col + i] = b.mode[3];
            if b.intra == 0 {
                ctx.above_ref_ctx[col + i] = vref;
                if ctx.h.filtermode == FILTER_SWITCHABLE {
                    ctx.above_filter_ctx[col + i] = filter_id as u8;
                }
            }
        }
        for i in 0..bh4 {
            td.left_intra_ctx[row7 + i] = b.intra;
            td.left_comp_ctx[row7 + i] = b.comp;
            td.left_mode_ctx[row7 + i] = b.mode[3];
            if b.intra == 0 {
                td.left_ref_ctx[row7 + i] = vref;
                if ctx.h.filtermode == FILTER_SWITCHABLE {
                    td.left_filter_ctx[row7 + i] = filter_id as u8;
                }
            }
        }

        if b.bs > BS_8x8 {
            let mv0 = b.mv[3][0];
            let mv1 = b.mv[3][1];
            td.left_mv_ctx[row7 * 2] = b.mv[1];
            td.left_mv_ctx[row7 * 2 + 1] = [mv0, mv1];
            ctx.above_mv_ctx[col * 2] = b.mv[2];
            ctx.above_mv_ctx[col * 2 + 1] = [mv0, mv1];
        } else {
            let mv0 = b.mv[3][0];
            let mv1 = b.mv[3][1];
            for n in 0..w4 * 2 {
                ctx.above_mv_ctx[col * 2 + n] = [mv0, mv1];
            }
            for n in 0..h4 * 2 {
                td.left_mv_ctx[row7 * 2 + n] = [mv0, mv1];
            }
        }
    }

    // Whole-frame MV cache ("FIXME kinda ugly" in the C).  Unconditional in
    // the C: for keyframes/intraonly frames this writes ref = -1 for every
    // 8x8 cell (a dead store, but part of the 1:1 port).
    for yy in 0..h4 {
        let o = (row + yy) * ctx.sb_cols * 8 + col;
        for xx in 0..w4 {
            let m = &mut ctx.mv[o + xx];
            if b.intra != 0 {
                m.ref_ = [-1, -1];
            } else if b.comp != 0 {
                m.ref_ = [b.ref_[0] as i8, b.ref_[1] as i8];
                m.mv[0] = b.mv[3][0];
                m.mv[1] = b.mv[3][1];
            } else {
                m.ref_[0] = b.ref_[0] as i8;
                m.ref_[1] = -1;
                m.mv[0] = b.mv[3][0];
            }
        }
    }

    td.b = b;
}

// ============================================================================
// Coefficient decoding (vp9block.c decode_coeffs)
// ============================================================================

/// `ff_vp9_scans[tx][txtp]` / `ff_vp9_scans_nb[tx][txtp]`.  `tx` is the
/// absolute transform index `4 * lossless + b->tx` (0..=4).
fn scan(tx: usize, txtp: usize) -> (&'static [i16], &'static [[i16; 2]]) {
    match (tx, txtp) {
        (0, 0) => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB),
        (0, 1) => (&COL_SCAN_4X4, &COL_SCAN_4X4_NB),
        (0, 2) => (&ROW_SCAN_4X4, &ROW_SCAN_4X4_NB),
        (0, _) => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB),
        (1, 0) => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NB),
        (1, 1) => (&COL_SCAN_8X8, &COL_SCAN_8X8_NB),
        (1, 2) => (&ROW_SCAN_8X8, &ROW_SCAN_8X8_NB),
        (1, _) => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NB),
        (2, 0) => (&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NB),
        (2, 1) => (&COL_SCAN_16X16, &COL_SCAN_16X16_NB),
        (2, 2) => (&ROW_SCAN_16X16, &ROW_SCAN_16X16_NB),
        (2, _) => (&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NB),
        (3, _) => (&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32_NB),
        _ => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB), // lossless
    }
}

/// `MERGE(la, end, step, rd)`: `la[n] = !!rd(&la[n])` (native-endian read).
fn merge_ctx(arr: &mut [u8], end: usize, step: usize) {
    let mut n = 0;
    while n < end {
        let v = match step {
            2 => u32::from(u16::from_le_bytes([arr[n], arr[n + 1]])) != 0,
            4 => {
                u32::from_le_bytes([arr[n], arr[n + 1], arr[n + 2], arr[n + 3]]) != 0
            }
            _ => {
                u64::from_le_bytes([
                    arr[n],
                    arr[n + 1],
                    arr[n + 2],
                    arr[n + 3],
                    arr[n + 4],
                    arr[n + 5],
                    arr[n + 6],
                    arr[n + 7],
                ]) != 0
            }
        };
        arr[n] = u8::from(v);
        n += step;
    }
}

/// `SPLAT(la, end, step, cond)`: replicate the nnz flag across a transform.
fn splat_ctx(arr: &mut [u8], end: usize, step: usize, cond: bool) {
    match step {
        2 => {
            let mut n = 1;
            while n < end {
                arr[n] = arr[n - 1];
                n += 2;
            }
        }
        4 => {
            let mut n = 0;
            while n < end {
                if cond {
                    let v = arr[n];
                    arr[n..n + 4].fill(v);
                } else {
                    let v = arr[n];
                    let cnt = (end - n - 1).min(3);
                    arr[n + 1..n + 1 + cnt].fill(v);
                }
                n += 4;
            }
        }
        _ => {
            let mut n = 0;
            while n < end {
                if cond {
                    let v = arr[n];
                    arr[n..n + 8].fill(v);
                } else {
                    let v = arr[n];
                    let cnt = (end - n - 1).min(7);
                    arr[n + 1..n + 1 + cnt].fill(v);
                }
                n += 8;
            }
        }
    }
}

/// `decode_coeffs` (vp9block.c).  Decodes the luma and both chroma
/// coefficient token streams for one block.  Returns non-zero if any
/// coefficient was decoded (`total_coeff`).
pub fn decode_coeffs(
    ctx: &mut Vp9Context,
    c: &mut VpxRangeCoder,
    td: &mut TileData,
    is8bitsperpixel: bool,
) -> i32 {
    let b = td.b;
    let row = td.row;
    let col = td.col;
    let mut w4 = usize::from(BWH_TAB[1][b.bs][0]) << 1;
    let mut h4 = usize::from(BWH_TAB[1][b.bs][1]) << 1;
    let mut end_x = (2 * (ctx.cols - col)).min(w4);
    let mut end_y = (2 * (ctx.rows - row)).min(h4);
    let qmul = ctx.h.segmentation.feat[b.seg_id as usize].qmul;
    let tx = 4 * usize::from(ctx.h.lossless) + b.tx;
    let y_band_counts = &BAND_COUNTS[b.tx];
    let uv_band_counts = &BAND_COUNTS[b.uvtx];
    let bytesperpixel = if is8bitsperpixel { 1 } else { 2 };
    let mut total_coeff = 0i32;

    // ---- luma tokens ----
    {
        let p = &ctx.prob.coef[b.tx][0][usize::from(b.intra == 0)];
        let a = &mut ctx.above_y_nnz_ctx[col * 2..];
        let l = &mut td.left_y_nnz_ctx[(row & 7) << 1..];
        let step = 1usize << b.tx;
        let n_step = step * step;

        if step >= 2 {
            merge_ctx(l, end_y, step);
            merge_ctx(a, end_x, step);
        }
        let mut n = 0usize;
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let mode_index = if b.bs > BS_8x8 && b.tx == TX_4X4 { n } else { 0 };
                let txtp = INTRA_TXFM_TYPE[b.mode[mode_index] as usize] as usize;
                let (sc, nb) = scan(tx, txtp);
                let ret = decode_coeffs_b_generic(
                    c,
                    &mut td.block[16 * n * bytesperpixel..],
                    16 * step * step,
                    b.tx == TX_32X32,
                    is8bitsperpixel,
                    ctx.h.bpp,
                    p,
                    usize::from(a[x] + l[y]),
                    sc,
                    nb,
                    y_band_counts,
                    &qmul[0],
                    &mut td.counts.coef[b.tx][0][usize::from(b.intra == 0)],
                    &mut td.counts.eob[b.tx][0][usize::from(b.intra == 0)],
                );
                a[x] = u8::from(ret != 0);
                l[y] = u8::from(ret != 0);
                total_coeff |= i32::from(ret != 0);
                td.eob[n] = ret as u16;
                x += step;
                n += n_step;
            }
            y += step;
        }
        if step >= 2 {
            splat_ctx(a, end_x, step, end_x == w4);
            splat_ctx(l, end_y, step, end_y == h4);
        }
    }

    // ---- chroma tokens ----
    w4 >>= ctx.ss_h;
    end_x >>= ctx.ss_h;
    h4 >>= ctx.ss_v;
    end_y >>= ctx.ss_v;
    let step = 1usize << b.uvtx;
    let n_step = step * step;
    let p = &ctx.prob.coef[b.uvtx][1][usize::from(b.intra == 0)];
    let (uvscan, uvnb) = scan(b.uvtx, 0);
    for pl in 0..2 {
        let a = &mut ctx.above_uv_nnz_ctx[pl][col << (1 - ctx.ss_h)..];
        let l = &mut td.left_uv_nnz_ctx[pl][(row & 7) << (1 - ctx.ss_v)..];
        if step >= 2 {
            merge_ctx(l, end_y, step);
            merge_ctx(a, end_x, step);
        }
        let mut n = 0usize;
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let ret = decode_coeffs_b_generic(
                    c,
                    &mut td.uvblock[pl][16 * n * bytesperpixel..],
                    16 * step * step,
                    b.uvtx == TX_32X32,
                    is8bitsperpixel,
                    ctx.h.bpp,
                    p,
                    usize::from(a[x] + l[y]),
                    uvscan,
                    uvnb,
                    uv_band_counts,
                    &qmul[1],
                    &mut td.counts.coef[b.uvtx][1][usize::from(b.intra == 0)],
                    &mut td.counts.eob[b.uvtx][1][usize::from(b.intra == 0)],
                );
                a[x] = u8::from(ret != 0);
                l[y] = u8::from(ret != 0);
                total_coeff |= i32::from(ret != 0);
                td.uveob[pl][n] = ret as u16;
                x += step;
                n += n_step;
            }
            y += step;
        }
        if step >= 2 {
            splat_ctx(a, end_x, step, end_x == w4);
            splat_ctx(l, end_y, step, end_y == h4);
        }
    }

    total_coeff
}

/// `decode_coeffs_8bpp`.
pub fn decode_coeffs_8bpp(ctx: &mut Vp9Context, c: &mut VpxRangeCoder, td: &mut TileData) -> i32 {
    decode_coeffs(ctx, c, td, true)
}

/// `decode_coeffs_16bpp`.
pub fn decode_coeffs_16bpp(ctx: &mut Vp9Context, c: &mut VpxRangeCoder, td: &mut TileData) -> i32 {
    decode_coeffs(ctx, c, td, false)
}

// ============================================================================
// Edge masks (vp9block.c mask_edges)
// ============================================================================

/// `mask_edges` (vp9block.c).  Computes the loop-filter edge masks for one
/// block into `mask[0=col, 1=row][8 rows][4: 0=16, 1=8, 2=4, 3=inner4]`.
#[allow(clippy::too_many_arguments)]
pub fn mask_edges(
    mask: &mut [[[u8; 4]; 8]; 2],
    ss_h: usize,
    ss_v: usize,
    row_and_7: usize,
    col_and_7: usize,
    w: usize,
    h: usize,
    col_end: usize,
    row_end: usize,
    tx: usize,
    skip_inter: bool,
) {
    const WIDE_FILTER_COL_MASK: [usize; 2] = [0x11, 0x01];
    const WIDE_FILTER_ROW_MASK: [usize; 2] = [0x03, 0x07];
    let mut w = w;
    let mut h = h;

    if tx == TX_4X4 && (ss_v | ss_h) != 0 {
        if h == ss_v {
            if row_and_7 & 1 != 0 {
                return;
            }
            if row_end == 0 {
                h += 1;
            }
        }
        if w == ss_h {
            if col_and_7 & 1 != 0 {
                return;
            }
            if col_end == 0 {
                w += 1;
            }
        }
    }

    if tx == TX_4X4 && !skip_inter {
        let t = 1usize << col_and_7;
        let m_col = (t << w) - t;
        let m_row_8 = m_col & WIDE_FILTER_COL_MASK[ss_h];
        let m_row_4 = m_col - m_row_8;

        for y in row_and_7..h + row_and_7 {
            let col_mask_id = 2 - usize::from(y & WIDE_FILTER_ROW_MASK[ss_v] == 0);

            mask[0][y][1] |= m_row_8 as u8;
            mask[0][y][2] |= m_row_4 as u8;
            if (ss_h & ss_v) != 0 && (col_end & 1) != 0 && (y & 1) != 0 {
                mask[1][y][col_mask_id] |= ((t << (w - 1)) - t) as u8;
            } else {
                mask[1][y][col_mask_id] |= m_col as u8;
            }
            if ss_h == 0 {
                mask[0][y][3] |= m_col as u8;
            }
            if ss_v == 0 {
                if ss_h != 0 && (col_end & 1) != 0 {
                    mask[1][y][3] |= ((t << (w - 1)) - t) as u8;
                } else {
                    mask[1][y][3] |= m_col as u8;
                }
            }
        }
    } else {
        let t = 1usize << col_and_7;
        let m_col = (t << w) - t;

        if !skip_inter {
            const MASKS: [usize; 4] = [0xff, 0x55, 0x11, 0x01];
            let mask_id = usize::from(tx == TX_8X8);
            let mut l2 = tx + ss_h - 1;
            let m_row = m_col & MASKS[l2];

            if ss_h != 0 && tx > TX_8X8 && (w ^ (w - 1)) == 1 {
                let m_row_16 = ((t << (w - 1)) - t) & MASKS[l2];
                let m_row_8 = m_row - m_row_16;
                for y in row_and_7..h + row_and_7 {
                    mask[0][y][0] |= m_row_16 as u8;
                    mask[0][y][1] |= m_row_8 as u8;
                }
            } else {
                for y in row_and_7..h + row_and_7 {
                    mask[0][y][mask_id] |= m_row as u8;
                }
            }

            l2 = tx + ss_v - 1;
            let step1d = 1usize << l2;
            if ss_v != 0 && tx > TX_8X8 && (h ^ (h - 1)) == 1 {
                let mut y = row_and_7;
                while y < h + row_and_7 - 1 {
                    mask[1][y][0] |= m_col as u8;
                    y += step1d;
                }
                if y - row_and_7 == h - 1 {
                    mask[1][y][1] |= m_col as u8;
                }
            } else {
                let mut y = row_and_7;
                while y < h + row_and_7 {
                    mask[1][y][mask_id] |= m_col as u8;
                    y += step1d;
                }
            }
        } else if tx != TX_4X4 {
            let mut mask_id = usize::from(tx == TX_8X8 || h == ss_v);
            mask[1][row_and_7][mask_id] |= m_col as u8;
            mask_id = usize::from(tx == TX_8X8 || w == ss_h);
            for y in row_and_7..h + row_and_7 {
                mask[0][y][mask_id] |= t as u8;
            }
        } else {
            let t8 = t & WIDE_FILTER_COL_MASK[ss_h];
            let t4 = t - t8;
            for y in row_and_7..h + row_and_7 {
                mask[0][y][2] |= t4 as u8;
                mask[0][y][1] |= t8 as u8;
            }
            mask[1][row_and_7][2 - usize::from(row_and_7 & WIDE_FILTER_ROW_MASK[ss_v] == 0)] |=
                m_col as u8;
        }
    }
}

// ============================================================================
// Block decode (vp9block.c ff_vp9_decode_block)
// ============================================================================

/// `ff_vp9_decode_block` (vp9block.c).  Decodes one block: mode info,
/// coefficients, emu-edge setup, reconstruction dispatch and loop-filter
/// edge masks.  Faithful to the C two-pass structure (`pass < 2` parses
/// mode/coefficients; `pass == 1` returns early; `pass == 2` reconstructs).
///
/// The C per-block pointer advance (`s->td[0].b++`, `.block +=`, ...) is
/// elided: this safe model reuses per-block coefficient buffers (see module
/// docs).  Reconstruction / MV / MC kernels are dispatched through
/// [`Vp9BlockOps`].
#[allow(clippy::too_many_arguments)]
pub fn ff_vp9_decode_block(
    ctx: &mut Vp9Context,
    c: &mut VpxRangeCoder,
    td: &mut TileData,
    row: usize,
    col: usize,
    lflvl: &mut Vp9Filter,
    yoff: isize,
    uvoff: isize,
    bl: usize,
    bp: usize,
) {
    let bs = bl * 3 + bp;
    let bytesperpixel = ctx.bytesperpixel;
    let w4 = usize::from(BWH_TAB[1][bs][0]);
    let h4 = usize::from(BWH_TAB[1][bs][1]);
    let f = ctx.frame;

    td.row = row;
    td.row7 = row & 7;
    td.col = col;
    td.col7 = col & 7;

    td.min_mv = Mv {
        x: -(128 + (col as i32) * 64) as i16,
        y: -(128 + (row as i32) * 64) as i16,
    };
    td.max_mv = Mv {
        x: (128 + (ctx.cols as i32 - col as i32 - w4 as i32) * 64) as i16,
        y: (128 + (ctx.rows as i32 - row as i32 - h4 as i32) * 64) as i16,
    };

    if ctx.pass < 2 {
        td.b.bs = bs;
        td.b.bl = bl;
        td.b.bp = bp;
        decode_mode(ctx, c, td);
        let mut b = td.b;
        b.uvtx = b.tx
            - usize::from(
                (ctx.ss_h != 0 && w4 * 2 == (1 << b.tx))
                    || (ctx.ss_v != 0 && h4 * 2 == (1 << b.tx)),
            );
        td.b = b;

        if let Some(bs_vec) = td.block_structure.as_mut() {
            bs_vec.push(BlockStructure {
                row: row as u32,
                col: col as u32,
                block_size_idx_x: w4.trailing_zeros(),
                block_size_idx_y: h4.trailing_zeros(),
            });
            td.nb_block_structure += 1;
        }

        if b.skip == 0 {
            let has_coeffs = if bytesperpixel == 1 {
                decode_coeffs_8bpp(ctx, c, td)
            } else {
                decode_coeffs_16bpp(ctx, c, td)
            };
            if has_coeffs == 0 && b.bs <= BS_8x8 && b.intra == 0 {
                td.b.skip = 1;
                ctx.above_skip_ctx[col..col + w4].fill(1);
                td.left_skip_ctx[td.row7..td.row7 + h4].fill(1);
            }
        } else {
            let row7 = td.row7;
            // SPLAT_ZERO_YUV(s->above, nnz_ctx, col, w4, h)
            ctx.above_y_nnz_ctx[col * 2..col * 2 + 2 * w4].fill(0);
            if ctx.ss_h != 0 {
                ctx.above_uv_nnz_ctx[0][col..col + w4].fill(0);
                ctx.above_uv_nnz_ctx[1][col..col + w4].fill(0);
            } else {
                ctx.above_uv_nnz_ctx[0][col * 2..col * 2 + 2 * w4].fill(0);
                ctx.above_uv_nnz_ctx[1][col * 2..col * 2 + 2 * w4].fill(0);
            }
            // SPLAT_ZERO_YUV(td->left, nnz_ctx, row7, h4, v)
            td.left_y_nnz_ctx[row7 * 2..row7 * 2 + 2 * h4].fill(0);
            if ctx.ss_v != 0 {
                td.left_uv_nnz_ctx[0][row7..row7 + h4].fill(0);
                td.left_uv_nnz_ctx[1][row7..row7 + h4].fill(0);
            } else {
                td.left_uv_nnz_ctx[0][row7 * 2..row7 * 2 + 2 * h4].fill(0);
                td.left_uv_nnz_ctx[1][row7 * 2..row7 * 2 + 2 * h4].fill(0);
            }
        }

        if ctx.pass == 1 {
            // C advances s->td[0].{b,block,uvblock,eob,uveob} here; elided.
            return;
        }
    }

    // emulated overhangs if the stride of the target buffer can't hold.
    let emu0 = ((col + w4) as i64) * 8 * (bytesperpixel as i64) > f.linesize[0] as i64
        || (row + h4) as i64 > ctx.rows as i64;
    let emu1 = (((col + w4) * 8 >> ctx.ss_h) as i64) * (bytesperpixel as i64)
        > f.linesize[1] as i64
        || (row + h4) as i64 > ctx.rows as i64;
    if emu0 {
        td.dst[0] = Dst::Tmp { plane: 0, off: 0 };
        td.y_stride = 128;
    } else {
        td.dst[0] = Dst::Frame {
            plane: 0,
            off: f.data[0] as isize + yoff,
        };
        td.y_stride = f.linesize[0] as usize;
    }
    if emu1 {
        td.dst[1] = Dst::Tmp { plane: 1, off: 0 };
        td.dst[2] = Dst::Tmp { plane: 2, off: 0 };
        td.uv_stride = 128;
    } else {
        td.dst[1] = Dst::Frame {
            plane: 1,
            off: f.data[1] as isize + uvoff,
        };
        td.dst[2] = Dst::Frame {
            plane: 2,
            off: f.data[2] as isize + uvoff,
        };
        td.uv_stride = f.linesize[1] as usize;
    }

    let b = td.b;
    if b.intra != 0 {
        if ctx.h.bpp > 8 {
            ctx.ops
                .as_mut()
                .intra_recon_16bpp(td, yoff, uvoff);
        } else {
            ctx.ops
                .as_mut()
                .intra_recon_8bpp(td, yoff, uvoff);
        }
    } else if ctx.h.bpp > 8 {
        ctx.ops.as_mut().inter_recon_16bpp(td);
    } else {
        ctx.ops.as_mut().inter_recon_8bpp(td);
    }

    if emu0 {
        let w = (ctx.cols - col).min(w4) * 8;
        let h = (ctx.rows - row).min(h4) * 8;
        let mut o = 0usize;
        let mut n = 0usize;
        while o < w {
            let bw = 64 >> n;
            debug_assert!(n <= 4);
            if w & bw != 0 {
                ctx.ops.as_mut().mc(
                    n,
                    Dst::Frame {
                        plane: 0,
                        off: f.data[0] as isize + yoff + (o as isize) * (bytesperpixel as isize),
                    },
                    f.linesize[0] as usize,
                    Dst::Tmp {
                        plane: 0,
                        off: (o as isize) * (bytesperpixel as isize),
                    },
                    128,
                    h,
                    0,
                    0,
                );
                o += bw;
            }
            n += 1;
        }
    }
    if emu1 {
        let w = (ctx.cols - col).min(w4) * 8 >> ctx.ss_h;
        let h = (ctx.rows - row).min(h4) * 8 >> ctx.ss_v;
        let mut o = 0usize;
        let mut n = ctx.ss_h;
        while o < w {
            let bw = 64 >> n;
            debug_assert!(n <= 4);
            if w & bw != 0 {
                ctx.ops.as_mut().mc(
                    n,
                    Dst::Frame {
                        plane: 1,
                        off: f.data[1] as isize + uvoff + (o as isize) * (bytesperpixel as isize),
                    },
                    f.linesize[1] as usize,
                    Dst::Tmp {
                        plane: 1,
                        off: (o as isize) * (bytesperpixel as isize),
                    },
                    128,
                    h,
                    0,
                    0,
                );
                ctx.ops.as_mut().mc(
                    n,
                    Dst::Frame {
                        plane: 2,
                        off: f.data[2] as isize + uvoff + (o as isize) * (bytesperpixel as isize),
                    },
                    f.linesize[2] as usize,
                    Dst::Tmp {
                        plane: 2,
                        off: (o as isize) * (bytesperpixel as isize),
                    },
                    128,
                    h,
                    0,
                    0,
                );
                o += bw;
            }
            n += 1;
        }
    }

    // pick filter level and find edges to apply filter to
    if ctx.h.filter_level != 0 {
        let seg = ctx.h.segmentation.feat[b.seg_id as usize];
        let lvl = seg.lflvl[if b.intra != 0 {
            0
        } else {
            b.ref_[0] as usize + 1
        }][usize::from(b.mode[3] != ZEROMV)];
        if lvl > 0 {
            let x_end = (ctx.cols - col).min(w4);
            let y_end = (ctx.rows - row).min(h4);
            let skip_inter = b.intra == 0 && b.skip != 0;
            let row7 = td.row7;
            let col7 = td.col7;

            setctx_2d(&mut lflvl.level[row7 * 8 + col7..], 8, w4, h4, lvl);
            mask_edges(
                &mut lflvl.mask[0],
                0,
                0,
                row7,
                col7,
                x_end,
                y_end,
                0,
                0,
                b.tx,
                skip_inter,
            );
            if ctx.ss_h != 0 || ctx.ss_v != 0 {
                let col_end = if ctx.cols & 1 != 0 && col + w4 >= ctx.cols {
                    ctx.cols & 7
                } else {
                    0
                };
                let row_end = if ctx.rows & 1 != 0 && row + h4 >= ctx.rows {
                    ctx.rows & 7
                } else {
                    0
                };
                mask_edges(
                    &mut lflvl.mask[1],
                    ctx.ss_h,
                    ctx.ss_v,
                    row7,
                    col7,
                    x_end,
                    y_end,
                    col_end,
                    row_end,
                    b.uvtx,
                    skip_inter,
                );
            }
        }
    }

    // C advances s->td[0].{b,block,uvblock,eob,uveob} here for pass == 2;
    // elided (per-block buffers, see module docs).
}

// ============================================================================
// Static tables (bit-exact copies from vp9data.c, via vp9_tables.rs)
// ============================================================================

pub static BWH_TAB: [[[u8; 2]; 13]; 2] = [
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
            [1, 1]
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
            [1, 1]
        ]
    ];

pub static SEGMENTATION_TREE: [[i8; 2]; 7] = [
        [1, 2],
        [3, 4],
        [5, 6],
        [0, -1],
        [-2, -3],
        [-4, -5],
        [-6, -7]
    ];

pub static INTRAMODE_TREE: [[i8; 2]; 9] = [
        [-2, 1],
        [-9, 2],
        [0, 3],
        [4, 6],
        [-1, 5],
        [-4, -5],
        [-3, 7],
        [-7, 8],
        [-6, -8]
    ];

pub static DEFAULT_KF_YMODE_PROBS: [[[u8; 9]; 10]; 10] = [
        [
            [43, 46, 168, 134, 107, 128, 69, 142, 92],
            [44, 29, 68, 159, 201, 177, 50, 57, 77],
            [63, 36, 126, 146, 123, 158, 60, 90, 96],
            [58, 38, 76, 114, 97, 172, 78, 133, 92],
            [46, 41, 76, 140, 63, 184, 69, 112, 57],
            [38, 32, 85, 140, 46, 112, 54, 151, 133],
            [39, 27, 61, 131, 110, 175, 44, 75, 136],
            [47, 35, 80, 100, 74, 143, 64, 163, 74],
            [52, 30, 74, 113, 130, 175, 51, 64, 58],
            [36, 61, 116, 114, 128, 162, 80, 125, 82]
        ],
        [
            [55, 44, 68, 166, 179, 192, 57, 57, 108],
            [42, 26, 11, 199, 241, 228, 23, 15, 85],
            [82, 26, 26, 171, 208, 204, 44, 32, 105],
            [68, 42, 19, 131, 160, 199, 55, 52, 83],
            [58, 50, 25, 139, 115, 232, 39, 52, 118],
            [50, 35, 33, 153, 104, 162, 64, 59, 131],
            [44, 24, 16, 150, 177, 202, 33, 19, 156],
            [53, 49, 21, 110, 116, 168, 59, 80, 76],
            [55, 27, 12, 153, 203, 218, 26, 27, 49],
            [38, 72, 19, 168, 203, 212, 50, 50, 107]
        ],
        [
            [92, 45, 102, 136, 116, 180, 74, 90, 100],
            [73, 32, 19, 187, 222, 215, 46, 34, 100],
            [137, 30, 42, 148, 151, 207, 70, 52, 91],
            [91, 30, 32, 116, 121, 186, 93, 86, 94],
            [72, 35, 36, 149, 68, 206, 68, 63, 105],
            [73, 31, 28, 138, 57, 124, 55, 122, 151],
            [67, 23, 21, 140, 126, 197, 40, 37, 171],
            [74, 32, 27, 107, 86, 160, 63, 134, 102],
            [86, 27, 28, 128, 154, 212, 45, 43, 53],
            [59, 67, 44, 140, 161, 202, 78, 67, 119]
        ],
        [
            [59, 38, 83, 112, 103, 162, 98, 136, 90],
            [62, 30, 23, 158, 200, 207, 59, 57, 50],
            [103, 26, 36, 129, 132, 201, 83, 80, 93],
            [67, 30, 29, 84, 86, 191, 102, 91, 59],
            [60, 32, 33, 112, 71, 220, 64, 89, 104],
            [53, 26, 34, 130, 56, 149, 84, 120, 103],
            [53, 21, 23, 133, 109, 210, 56, 77, 172],
            [61, 29, 29, 93, 97, 165, 83, 175, 162],
            [77, 19, 29, 112, 142, 228, 55, 66, 36],
            [47, 47, 43, 114, 137, 181, 100, 99, 95]
        ],
        [
            [53, 40, 55, 139, 69, 183, 61, 80, 110],
            [40, 29, 19, 161, 180, 207, 43, 24, 91],
            [69, 23, 29, 128, 83, 199, 46, 44, 101],
            [60, 34, 19, 105, 61, 198, 53, 64, 89],
            [52, 31, 22, 158, 40, 209, 58, 62, 89],
            [44, 31, 29, 147, 46, 158, 56, 102, 198],
            [35, 19, 12, 135, 87, 209, 41, 45, 167],
            [51, 38, 25, 113, 58, 164, 70, 93, 97],
            [55, 25, 21, 118, 95, 215, 38, 39, 66],
            [47, 54, 34, 146, 108, 203, 72, 103, 151]
        ],
        [
            [46, 27, 80, 150, 55, 124, 55, 121, 135],
            [36, 23, 27, 165, 149, 166, 54, 64, 118],
            [64, 19, 37, 156, 66, 138, 49, 95, 133],
            [53, 21, 36, 131, 63, 163, 60, 109, 81],
            [40, 26, 35, 154, 40, 185, 51, 97, 123],
            [35, 19, 34, 179, 19, 97, 48, 129, 124],
            [36, 20, 26, 136, 62, 164, 33, 77, 154],
            [45, 26, 28, 129, 45, 129, 49, 147, 123],
            [45, 18, 32, 130, 90, 157, 40, 79, 91],
            [38, 44, 51, 136, 74, 162, 57, 97, 121]
        ],
        [
            [56, 39, 58, 133, 117, 173, 48, 53, 187],
            [35, 21, 12, 161, 212, 207, 20, 23, 145],
            [75, 17, 22, 136, 138, 185, 32, 34, 166],
            [56, 29, 19, 117, 109, 181, 55, 68, 112],
            [47, 29, 17, 153, 64, 220, 59, 51, 114],
            [46, 16, 24, 136, 76, 147, 41, 64, 172],
            [34, 17, 11, 108, 152, 187, 13, 15, 209],
            [55, 30, 18, 122, 79, 179, 44, 88, 116],
            [51, 24, 14, 115, 133, 209, 32, 26, 104],
            [37, 49, 25, 129, 168, 164, 41, 54, 148]
        ],
        [
            [48, 34, 86, 101, 92, 146, 78, 179, 134],
            [47, 22, 24, 138, 187, 178, 68, 69, 59],
            [78, 23, 39, 111, 117, 170, 74, 124, 94],
            [56, 25, 33, 105, 112, 187, 95, 177, 129],
            [48, 31, 27, 114, 63, 183, 82, 116, 56],
            [43, 28, 37, 121, 63, 123, 61, 192, 169],
            [42, 17, 24, 109, 97, 177, 56, 76, 122],
            [46, 23, 32, 74, 86, 150, 67, 183, 88],
            [58, 18, 28, 105, 139, 182, 70, 92, 63],
            [36, 38, 48, 92, 122, 165, 88, 137, 91]
        ],
        [
            [62, 44, 61, 123, 105, 189, 48, 57, 64],
            [47, 25, 17, 175, 222, 220, 24, 30, 86],
            [82, 22, 32, 127, 143, 213, 39, 41, 70],
            [68, 36, 17, 106, 102, 206, 59, 74, 74],
            [57, 39, 23, 151, 68, 216, 55, 63, 58],
            [49, 30, 35, 141, 70, 168, 82, 40, 115],
            [51, 25, 15, 136, 129, 202, 38, 35, 139],
            [59, 39, 19, 114, 75, 180, 77, 104, 42],
            [68, 26, 16, 111, 141, 215, 29, 28, 28],
            [40, 61, 26, 126, 152, 206, 61, 59, 93]
        ],
        [
            [44, 78, 115, 132, 119, 173, 71, 112, 93],
            [39, 38, 21, 184, 227, 206, 42, 32, 64],
            [65, 70, 60, 155, 159, 199, 61, 60, 81],
            [58, 47, 36, 124, 137, 193, 80, 82, 78],
            [49, 50, 35, 144, 95, 205, 63, 78, 59],
            [41, 53, 52, 148, 71, 142, 65, 128, 51],
            [40, 36, 28, 143, 143, 202, 40, 55, 137],
            [42, 44, 44, 104, 105, 164, 64, 130, 80],
            [52, 34, 29, 129, 183, 227, 42, 35, 43],
            [43, 81, 53, 140, 169, 204, 68, 84, 72]
        ]
    ];

pub static DEFAULT_KF_UVMODE_PROBS: [[u8; 9]; 10] = [
        [118, 15, 123, 148, 131, 101, 44, 93, 131],
        [113, 12, 23, 188, 226, 142, 26, 32, 125],
        [144, 11, 54, 157, 195, 130, 46, 58, 108],
        [120, 11, 50, 123, 163, 135, 64, 77, 103],
        [113, 9, 36, 155, 111, 157, 32, 44, 161],
        [116, 9, 55, 176, 76, 96, 37, 61, 149],
        [115, 9, 28, 141, 161, 167, 21, 25, 193],
        [116, 12, 64, 120, 140, 125, 49, 115, 121],
        [120, 12, 32, 145, 195, 142, 32, 38, 86],
        [102, 19, 66, 162, 182, 122, 35, 59, 128]
    ];

pub static INTER_MODE_TREE: [[i8; 2]; 3] = [
        [-12, 1],
        [-10, 2],
        [-11, -13]
    ];

pub static FILTER_TREE: [[i8; 2]; 2] = [
        [0, 1],
        [-1, -2]
    ];

pub static DEFAULT_SCAN_4X4: [i16; 16] = [0, 1, 4, 5, 2, 8, 3, 6, 12, 9, 7, 10, 13, 11, 14, 15];

pub static COL_SCAN_4X4: [i16; 16] = [0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 10, 12, 13, 11, 14, 15];

pub static ROW_SCAN_4X4: [i16; 16] = [0, 4, 1, 8, 5, 12, 9, 2, 6, 13, 3, 10, 7, 14, 11, 15];

pub static DEFAULT_SCAN_8X8: [i16; 64] = [
        0, 1, 8, 2, 9, 16, 10, 3, 17, 24, 18, 11, 4, 25, 32, 19, 12, 26, 5, 33, 20, 27, 40, 13, 34, 6,
        41, 28, 21, 35, 42, 48, 14, 7, 36, 29, 43, 56, 49, 22, 15, 37, 50, 44, 57, 30, 23, 51, 45, 58,
        38, 31, 52, 59, 39, 46, 53, 60, 47, 54, 61, 55, 62, 63,
    ];

pub static COL_SCAN_8X8: [i16; 64] = [
        0, 1, 2, 8, 3, 9, 4, 10, 16, 5, 11, 17, 12, 18, 6, 24, 19, 13, 25, 7, 26, 20, 32, 14, 27, 21,
        33, 28, 34, 15, 22, 35, 40, 29, 41, 36, 23, 30, 42, 37, 48, 43, 31, 44, 49, 38, 50, 56, 45, 39,
        51, 57, 52, 46, 58, 53, 59, 47, 60, 54, 61, 55, 62, 63,
    ];

pub static ROW_SCAN_8X8: [i16; 64] = [
        0, 8, 16, 1, 9, 24, 2, 17, 32, 10, 25, 3, 40, 18, 11, 33, 26, 19, 4, 48, 41, 34, 12, 27, 56,
        20, 5, 42, 35, 13, 49, 28, 6, 21, 43, 36, 14, 50, 29, 57, 7, 44, 22, 37, 51, 15, 58, 30, 23,
        45, 52, 38, 59, 31, 46, 53, 39, 60, 47, 61, 54, 62, 55, 63,
    ];

pub static DEFAULT_SCAN_16X16: [i16; 256] = [
        0, 1, 16, 2, 17, 32, 3, 18, 33, 48, 4, 34, 19, 49, 20, 5, 35, 64, 50, 36, 65, 21, 6, 51, 80,
        66, 37, 22, 52, 7, 81, 67, 38, 82, 53, 23, 96, 68, 8, 83, 97, 54, 39, 69, 112, 24, 98, 84, 70,
        55, 9, 40, 85, 99, 113, 128, 25, 114, 100, 71, 86, 56, 10, 41, 115, 101, 129, 116, 72, 87, 26,
        130, 144, 102, 57, 11, 42, 117, 131, 145, 88, 103, 27, 73, 132, 118, 146, 58, 160, 12, 43, 133,
        147, 104, 89, 119, 161, 74, 148, 134, 28, 162, 59, 13, 176, 120, 149, 90, 135, 105, 163, 44,
        75, 177, 164, 29, 150, 121, 136, 178, 165, 14, 106, 60, 91, 151, 45, 179, 192, 137, 166, 122,
        76, 180, 152, 30, 61, 15, 107, 167, 181, 193, 92, 208, 46, 138, 123, 153, 194, 77, 168, 182,
        31, 195, 209, 183, 108, 139, 62, 154, 47, 196, 93, 169, 210, 197, 224, 124, 184, 211, 78, 109,
        170, 155, 63, 198, 212, 185, 225, 240, 140, 94, 199, 125, 79, 213, 226, 171, 186, 156, 214,
        200, 110, 227, 141, 95, 241, 215, 228, 201, 126, 242, 187, 172, 157, 229, 111, 216, 243, 142,
        202, 230, 127, 217, 244, 173, 188, 231, 158, 203, 143, 245, 218, 232, 189, 246, 159, 174, 233,
        247, 219, 204, 175, 190, 248, 234, 205, 220, 249, 191, 235, 221, 250, 206, 222, 251, 236, 207,
        237, 223, 252, 238, 253, 239, 254, 255,
    ];

pub static COL_SCAN_16X16: [i16; 256] = [
        0, 1, 2, 3, 16, 4, 17, 5, 18, 6, 19, 32, 20, 7, 33, 21, 34, 8, 35, 22, 48, 36, 9, 49, 23, 50,
        37, 10, 38, 51, 24, 64, 52, 11, 65, 39, 25, 53, 66, 54, 40, 67, 12, 80, 26, 68, 55, 81, 41, 69,
        13, 27, 82, 56, 70, 83, 42, 14, 84, 96, 71, 28, 57, 85, 97, 15, 72, 98, 43, 86, 58, 99, 29, 87,
        100, 112, 73, 44, 101, 59, 30, 113, 88, 114, 74, 128, 102, 45, 31, 115, 60, 103, 89, 116, 75,
        129, 117, 46, 104, 90, 61, 130, 118, 131, 132, 105, 76, 47, 119, 144, 91, 62, 133, 106, 145,
        120, 146, 134, 77, 147, 121, 92, 135, 148, 63, 107, 136, 122, 93, 149, 160, 78, 150, 137, 108,
        161, 162, 151, 123, 79, 138, 163, 152, 94, 164, 109, 165, 153, 124, 139, 176, 166, 95, 177,
        167, 110, 154, 178, 125, 179, 140, 168, 155, 111, 180, 192, 181, 169, 141, 126, 182, 193, 194,
        156, 183, 170, 195, 127, 142, 196, 184, 208, 197, 157, 171, 143, 185, 198, 209, 199, 210, 172,
        158, 186, 211, 224, 212, 200, 240, 159, 213, 225, 187, 201, 173, 226, 214, 215, 227, 202, 228,
        188, 241, 216, 174, 229, 242, 203, 243, 217, 230, 175, 189, 244, 231, 204, 218, 232, 245, 219,
        246, 190, 233, 205, 191, 247, 234, 248, 220, 206, 249, 235, 221, 207, 250, 236, 222, 251, 223,
        237, 238, 252, 239, 253, 254, 255,
    ];

pub static ROW_SCAN_16X16: [i16; 256] = [
        0, 16, 32, 1, 48, 17, 64, 33, 2, 80, 18, 49, 96, 34, 3, 65, 19, 112, 50, 81, 35, 4, 128, 66,
        20, 97, 51, 82, 5, 144, 36, 67, 113, 98, 21, 52, 160, 83, 129, 37, 68, 6, 114, 176, 99, 53, 22,
        84, 145, 38, 69, 130, 7, 115, 192, 100, 54, 23, 85, 161, 146, 131, 39, 70, 208, 116, 8, 101,
        177, 55, 86, 24, 162, 147, 132, 71, 224, 117, 40, 102, 9, 148, 56, 87, 193, 163, 240, 133, 178,
        25, 118, 72, 41, 103, 164, 10, 149, 88, 134, 209, 179, 57, 119, 194, 26, 73, 165, 150, 104, 42,
        135, 11, 180, 120, 89, 225, 195, 58, 27, 210, 151, 181, 166, 74, 43, 105, 12, 136, 90, 59, 241,
        121, 28, 196, 167, 211, 152, 44, 182, 137, 75, 13, 226, 106, 122, 60, 197, 91, 168, 29, 183,
        153, 14, 76, 212, 138, 45, 107, 15, 198, 92, 227, 169, 30, 123, 154, 61, 242, 184, 213, 139,
        46, 77, 31, 108, 170, 199, 185, 124, 228, 93, 155, 214, 62, 140, 243, 78, 47, 200, 109, 186,
        171, 201, 94, 63, 215, 229, 156, 79, 125, 141, 110, 216, 187, 172, 244, 202, 230, 217, 95, 157,
        126, 245, 111, 142, 231, 188, 127, 158, 218, 173, 232, 246, 233, 203, 143, 247, 174, 189, 159,
        219, 204, 248, 234, 249, 175, 190, 220, 205, 250, 235, 191, 221, 251, 236, 206, 252, 222, 207,
        237, 223, 253, 238, 254, 239, 255,
    ];

pub static DEFAULT_SCAN_32X32: [i16; 1024] = [
        0, 1, 32, 2, 33, 64, 3, 34, 65, 4, 96, 35, 66, 5, 36, 97, 67, 128, 98, 68, 37, 6, 129, 99, 7,
        160, 69, 38, 130, 100, 161, 131, 39, 70, 8, 101, 162, 132, 192, 71, 40, 9, 102, 163, 133, 193,
        72, 224, 103, 41, 164, 10, 194, 134, 165, 73, 104, 135, 225, 42, 195, 11, 256, 166, 226, 196,
        74, 105, 136, 43, 12, 167, 197, 227, 257, 75, 106, 137, 228, 44, 198, 168, 258, 288, 13, 229,
        76, 107, 199, 138, 259, 169, 289, 45, 230, 260, 200, 108, 14, 170, 139, 320, 290, 77, 231, 261,
        46, 201, 140, 291, 109, 232, 321, 262, 171, 78, 292, 15, 322, 202, 263, 352, 172, 293, 233,
        141, 323, 110, 47, 203, 264, 234, 294, 353, 324, 16, 79, 204, 265, 295, 325, 173, 354, 142,
        235, 384, 48, 296, 111, 266, 355, 326, 80, 17, 205, 236, 174, 356, 385, 327, 143, 297, 267,
        357, 386, 112, 49, 328, 298, 206, 416, 237, 358, 387, 81, 175, 18, 329, 359, 388, 299, 330,
        389, 113, 417, 238, 360, 50, 207, 418, 390, 331, 19, 448, 361, 82, 419, 391, 239, 51, 362, 420,
        114, 449, 480, 421, 83, 363, 450, 422, 512, 451, 423, 115, 452, 481, 453, 482, 454, 544, 483,
        455, 513, 484, 514, 485, 515, 486, 545, 576, 487, 546, 547, 608, 577, 578, 579, 609, 610, 611,
        20, 144, 268, 392, 516, 640, 21, 52, 145, 176, 269, 300, 393, 424, 517, 548, 641, 672, 22, 53,
        84, 146, 177, 208, 270, 301, 332, 394, 425, 456, 518, 549, 580, 642, 673, 704, 23, 54, 85, 116,
        147, 178, 209, 240, 271, 302, 333, 364, 395, 426, 457, 488, 519, 550, 581, 612, 643, 674, 705,
        736, 55, 86, 117, 179, 210, 241, 303, 334, 365, 427, 458, 489, 551, 582, 613, 675, 706, 737,
        87, 118, 211, 242, 335, 366, 459, 490, 583, 614, 707, 738, 119, 243, 367, 491, 615, 739, 24,
        148, 272, 396, 520, 644, 768, 25, 56, 149, 180, 273, 304, 397, 428, 521, 552, 645, 676, 769,
        800, 26, 57, 88, 150, 181, 212, 274, 305, 336, 398, 429, 460, 522, 553, 584, 646, 677, 708,
        770, 801, 832, 27, 58, 89, 120, 151, 182, 213, 244, 275, 306, 337, 368, 399, 430, 461, 492,
        523, 554, 585, 616, 647, 678, 709, 740, 771, 802, 833, 864, 59, 90, 121, 183, 214, 245, 307,
        338, 369, 431, 462, 493, 555, 586, 617, 679, 710, 741, 803, 834, 865, 91, 122, 215, 246, 339,
        370, 463, 494, 587, 618, 711, 742, 835, 866, 123, 247, 371, 495, 619, 743, 867, 28, 152, 276,
        400, 524, 648, 772, 896, 29, 60, 153, 184, 277, 308, 401, 432, 525, 556, 649, 680, 773, 804,
        897, 928, 30, 61, 92, 154, 185, 216, 278, 309, 340, 402, 433, 464, 526, 557, 588, 650, 681,
        712, 774, 805, 836, 898, 929, 960, 31, 62, 93, 124, 155, 186, 217, 248, 279, 310, 341, 372,
        403, 434, 465, 496, 527, 558, 589, 620, 651, 682, 713, 744, 775, 806, 837, 868, 899, 930, 961,
        992, 63, 94, 125, 187, 218, 249, 311, 342, 373, 435, 466, 497, 559, 590, 621, 683, 714, 745,
        807, 838, 869, 931, 962, 993, 95, 126, 219, 250, 343, 374, 467, 498, 591, 622, 715, 746, 839,
        870, 963, 994, 127, 251, 375, 499, 623, 747, 871, 995, 156, 280, 404, 528, 652, 776, 900, 157,
        188, 281, 312, 405, 436, 529, 560, 653, 684, 777, 808, 901, 932, 158, 189, 220, 282, 313, 344,
        406, 437, 468, 530, 561, 592, 654, 685, 716, 778, 809, 840, 902, 933, 964, 159, 190, 221, 252,
        283, 314, 345, 376, 407, 438, 469, 500, 531, 562, 593, 624, 655, 686, 717, 748, 779, 810, 841,
        872, 903, 934, 965, 996, 191, 222, 253, 315, 346, 377, 439, 470, 501, 563, 594, 625, 687, 718,
        749, 811, 842, 873, 935, 966, 997, 223, 254, 347, 378, 471, 502, 595, 626, 719, 750, 843, 874,
        967, 998, 255, 379, 503, 627, 751, 875, 999, 284, 408, 532, 656, 780, 904, 285, 316, 409, 440,
        533, 564, 657, 688, 781, 812, 905, 936, 286, 317, 348, 410, 441, 472, 534, 565, 596, 658, 689,
        720, 782, 813, 844, 906, 937, 968, 287, 318, 349, 380, 411, 442, 473, 504, 535, 566, 597, 628,
        659, 690, 721, 752, 783, 814, 845, 876, 907, 938, 969, 1000, 319, 350, 381, 443, 474, 505, 567,
        598, 629, 691, 722, 753, 815, 846, 877, 939, 970, 1001, 351, 382, 475, 506, 599, 630, 723, 754,
        847, 878, 971, 1002, 383, 507, 631, 755, 879, 1003, 412, 536, 660, 784, 908, 413, 444, 537,
        568, 661, 692, 785, 816, 909, 940, 414, 445, 476, 538, 569, 600, 662, 693, 724, 786, 817, 848,
        910, 941, 972, 415, 446, 477, 508, 539, 570, 601, 632, 663, 694, 725, 756, 787, 818, 849, 880,
        911, 942, 973, 1004, 447, 478, 509, 571, 602, 633, 695, 726, 757, 819, 850, 881, 943, 974,
        1005, 479, 510, 603, 634, 727, 758, 851, 882, 975, 1006, 511, 635, 759, 883, 1007, 540, 664,
        788, 912, 541, 572, 665, 696, 789, 820, 913, 944, 542, 573, 604, 666, 697, 728, 790, 821, 852,
        914, 945, 976, 543, 574, 605, 636, 667, 698, 729, 760, 791, 822, 853, 884, 915, 946, 977, 1008,
        575, 606, 637, 699, 730, 761, 823, 854, 885, 947, 978, 1009, 607, 638, 731, 762, 855, 886, 979,
        1010, 639, 763, 887, 1011, 668, 792, 916, 669, 700, 793, 824, 917, 948, 670, 701, 732, 794,
        825, 856, 918, 949, 980, 671, 702, 733, 764, 795, 826, 857, 888, 919, 950, 981, 1012, 703, 734,
        765, 827, 858, 889, 951, 982, 1013, 735, 766, 859, 890, 983, 1014, 767, 891, 1015, 796, 920,
        797, 828, 921, 952, 798, 829, 860, 922, 953, 984, 799, 830, 861, 892, 923, 954, 985, 1016, 831,
        862, 893, 955, 986, 1017, 863, 894, 987, 1018, 895, 1019, 924, 925, 956, 926, 957, 988, 927,
        958, 989, 1020, 959, 990, 1021, 991, 1022, 1023,
    ];

pub static DEFAULT_SCAN_4X4_NB: [[i16; 2]; 16] = [
        [0, 0],
        [0, 0],
        [4, 1],
        [1, 1],
        [4, 4],
        [2, 2],
        [5, 2],
        [8, 8],
        [8, 5],
        [6, 3],
        [9, 6],
        [12, 9],
        [10, 7],
        [13, 10],
        [14, 11],
        [0, 0]
    ];

pub static COL_SCAN_4X4_NB: [[i16; 2]; 16] = [
        [0, 0],
        [1, 1],
        [0, 0],
        [2, 2],
        [4, 4],
        [5, 5],
        [4, 4],
        [6, 6],
        [8, 8],
        [9, 9],
        [8, 8],
        [12, 12],
        [10, 10],
        [13, 13],
        [14, 14],
        [0, 0]
    ];

pub static ROW_SCAN_4X4_NB: [[i16; 2]; 16] = [
        [0, 0],
        [0, 0],
        [4, 4],
        [1, 1],
        [8, 8],
        [5, 5],
        [1, 1],
        [2, 2],
        [9, 9],
        [2, 2],
        [6, 6],
        [3, 3],
        [10, 10],
        [7, 7],
        [11, 11],
        [0, 0]
    ];

pub static DEFAULT_SCAN_8X8_NB: [[i16; 2]; 64] = [
        [0, 0],
        [0, 0],
        [1, 1],
        [8, 1],
        [8, 8],
        [9, 2],
        [2, 2],
        [16, 9],
        [16, 16],
        [17, 10],
        [10, 3],
        [3, 3],
        [24, 17],
        [24, 24],
        [18, 11],
        [11, 4],
        [25, 18],
        [4, 4],
        [32, 25],
        [19, 12],
        [26, 19],
        [32, 32],
        [12, 5],
        [33, 26],
        [5, 5],
        [40, 33],
        [27, 20],
        [20, 13],
        [34, 27],
        [41, 34],
        [40, 40],
        [13, 6],
        [6, 6],
        [35, 28],
        [28, 21],
        [42, 35],
        [48, 48],
        [48, 41],
        [21, 14],
        [14, 7],
        [36, 29],
        [49, 42],
        [43, 36],
        [56, 49],
        [29, 22],
        [22, 15],
        [50, 43],
        [44, 37],
        [57, 50],
        [37, 30],
        [30, 23],
        [51, 44],
        [58, 51],
        [38, 31],
        [45, 38],
        [52, 45],
        [59, 52],
        [46, 39],
        [53, 46],
        [60, 53],
        [54, 47],
        [61, 54],
        [62, 55],
        [0, 0]
    ];

pub static COL_SCAN_8X8_NB: [[i16; 2]; 64] = [
        [0, 0],
        [1, 1],
        [0, 0],
        [2, 2],
        [8, 8],
        [3, 3],
        [9, 9],
        [8, 8],
        [4, 4],
        [10, 10],
        [16, 16],
        [11, 11],
        [17, 17],
        [5, 5],
        [16, 16],
        [18, 18],
        [12, 12],
        [24, 24],
        [6, 6],
        [25, 25],
        [19, 19],
        [24, 24],
        [13, 13],
        [26, 26],
        [20, 20],
        [32, 32],
        [27, 27],
        [33, 33],
        [14, 14],
        [21, 21],
        [34, 34],
        [32, 32],
        [28, 28],
        [40, 40],
        [35, 35],
        [22, 22],
        [29, 29],
        [41, 41],
        [36, 36],
        [40, 40],
        [42, 42],
        [30, 30],
        [43, 43],
        [48, 48],
        [37, 37],
        [49, 49],
        [48, 48],
        [44, 44],
        [38, 38],
        [50, 50],
        [56, 56],
        [51, 51],
        [45, 45],
        [57, 57],
        [52, 52],
        [58, 58],
        [46, 46],
        [59, 59],
        [53, 53],
        [60, 60],
        [54, 54],
        [61, 61],
        [62, 62],
        [0, 0]
    ];

pub static ROW_SCAN_8X8_NB: [[i16; 2]; 64] = [
        [0, 0],
        [8, 8],
        [0, 0],
        [1, 1],
        [16, 16],
        [1, 1],
        [9, 9],
        [24, 24],
        [2, 2],
        [17, 17],
        [2, 2],
        [32, 32],
        [10, 10],
        [3, 3],
        [25, 25],
        [18, 18],
        [11, 11],
        [3, 3],
        [40, 40],
        [33, 33],
        [26, 26],
        [4, 4],
        [19, 19],
        [48, 48],
        [12, 12],
        [4, 4],
        [34, 34],
        [27, 27],
        [5, 5],
        [41, 41],
        [20, 20],
        [5, 5],
        [13, 13],
        [35, 35],
        [28, 28],
        [6, 6],
        [42, 42],
        [21, 21],
        [49, 49],
        [6, 6],
        [36, 36],
        [14, 14],
        [29, 29],
        [43, 43],
        [7, 7],
        [50, 50],
        [22, 22],
        [15, 15],
        [37, 37],
        [44, 44],
        [30, 30],
        [51, 51],
        [23, 23],
        [38, 38],
        [45, 45],
        [31, 31],
        [52, 52],
        [39, 39],
        [53, 53],
        [46, 46],
        [54, 54],
        [47, 47],
        [55, 55],
        [0, 0]
    ];

pub static DEFAULT_SCAN_16X16_NB: [[i16; 2]; 256] = [
        [0, 0],
        [0, 0],
        [1, 1],
        [16, 1],
        [16, 16],
        [2, 2],
        [17, 2],
        [32, 17],
        [32, 32],
        [3, 3],
        [33, 18],
        [18, 3],
        [48, 33],
        [19, 4],
        [4, 4],
        [34, 19],
        [48, 48],
        [49, 34],
        [35, 20],
        [64, 49],
        [20, 5],
        [5, 5],
        [50, 35],
        [64, 64],
        [65, 50],
        [36, 21],
        [21, 6],
        [51, 36],
        [6, 6],
        [80, 65],
        [66, 51],
        [37, 22],
        [81, 66],
        [52, 37],
        [22, 7],
        [80, 80],
        [67, 52],
        [7, 7],
        [82, 67],
        [96, 81],
        [53, 38],
        [38, 23],
        [68, 53],
        [96, 96],
        [23, 8],
        [97, 82],
        [83, 68],
        [69, 54],
        [54, 39],
        [8, 8],
        [39, 24],
        [84, 69],
        [98, 83],
        [112, 97],
        [112, 112],
        [24, 9],
        [113, 98],
        [99, 84],
        [70, 55],
        [85, 70],
        [55, 40],
        [9, 9],
        [40, 25],
        [114, 99],
        [100, 85],
        [128, 113],
        [115, 100],
        [71, 56],
        [86, 71],
        [25, 10],
        [129, 114],
        [128, 128],
        [101, 86],
        [56, 41],
        [10, 10],
        [41, 26],
        [116, 101],
        [130, 115],
        [144, 129],
        [87, 72],
        [102, 87],
        [26, 11],
        [72, 57],
        [131, 116],
        [117, 102],
        [145, 130],
        [57, 42],
        [144, 144],
        [11, 11],
        [42, 27],
        [132, 117],
        [146, 131],
        [103, 88],
        [88, 73],
        [118, 103],
        [160, 145],
        [73, 58],
        [147, 132],
        [133, 118],
        [27, 12],
        [161, 146],
        [58, 43],
        [12, 12],
        [160, 160],
        [119, 104],
        [148, 133],
        [89, 74],
        [134, 119],
        [104, 89],
        [162, 147],
        [43, 28],
        [74, 59],
        [176, 161],
        [163, 148],
        [28, 13],
        [149, 134],
        [120, 105],
        [135, 120],
        [177, 162],
        [164, 149],
        [13, 13],
        [105, 90],
        [59, 44],
        [90, 75],
        [150, 135],
        [44, 29],
        [178, 163],
        [176, 176],
        [136, 121],
        [165, 150],
        [121, 106],
        [75, 60],
        [179, 164],
        [151, 136],
        [29, 14],
        [60, 45],
        [14, 14],
        [106, 91],
        [166, 151],
        [180, 165],
        [192, 177],
        [91, 76],
        [192, 192],
        [45, 30],
        [137, 122],
        [122, 107],
        [152, 137],
        [193, 178],
        [76, 61],
        [167, 152],
        [181, 166],
        [30, 15],
        [194, 179],
        [208, 193],
        [182, 167],
        [107, 92],
        [138, 123],
        [61, 46],
        [153, 138],
        [46, 31],
        [195, 180],
        [92, 77],
        [168, 153],
        [209, 194],
        [196, 181],
        [208, 208],
        [123, 108],
        [183, 168],
        [210, 195],
        [77, 62],
        [108, 93],
        [169, 154],
        [154, 139],
        [62, 47],
        [197, 182],
        [211, 196],
        [184, 169],
        [224, 209],
        [224, 224],
        [139, 124],
        [93, 78],
        [198, 183],
        [124, 109],
        [78, 63],
        [212, 197],
        [225, 210],
        [170, 155],
        [185, 170],
        [155, 140],
        [213, 198],
        [199, 184],
        [109, 94],
        [226, 211],
        [140, 125],
        [94, 79],
        [240, 225],
        [214, 199],
        [227, 212],
        [200, 185],
        [125, 110],
        [241, 226],
        [186, 171],
        [171, 156],
        [156, 141],
        [228, 213],
        [110, 95],
        [215, 200],
        [242, 227],
        [141, 126],
        [201, 186],
        [229, 214],
        [126, 111],
        [216, 201],
        [243, 228],
        [172, 157],
        [187, 172],
        [230, 215],
        [157, 142],
        [202, 187],
        [142, 127],
        [244, 229],
        [217, 202],
        [231, 216],
        [188, 173],
        [245, 230],
        [158, 143],
        [173, 158],
        [232, 217],
        [246, 231],
        [218, 203],
        [203, 188],
        [174, 159],
        [189, 174],
        [247, 232],
        [233, 218],
        [204, 189],
        [219, 204],
        [248, 233],
        [190, 175],
        [234, 219],
        [220, 205],
        [249, 234],
        [205, 190],
        [221, 206],
        [250, 235],
        [235, 220],
        [206, 191],
        [236, 221],
        [222, 207],
        [251, 236],
        [237, 222],
        [252, 237],
        [238, 223],
        [253, 238],
        [254, 239],
        [0, 0]
    ];

pub static COL_SCAN_16X16_NB: [[i16; 2]; 256] = [
        [0, 0],
        [1, 1],
        [2, 2],
        [0, 0],
        [3, 3],
        [16, 16],
        [4, 4],
        [17, 17],
        [5, 5],
        [18, 18],
        [16, 16],
        [19, 19],
        [6, 6],
        [32, 32],
        [20, 20],
        [33, 33],
        [7, 7],
        [34, 34],
        [21, 21],
        [32, 32],
        [35, 35],
        [8, 8],
        [48, 48],
        [22, 22],
        [49, 49],
        [36, 36],
        [9, 9],
        [37, 37],
        [50, 50],
        [23, 23],
        [48, 48],
        [51, 51],
        [10, 10],
        [64, 64],
        [38, 38],
        [24, 24],
        [52, 52],
        [65, 65],
        [53, 53],
        [39, 39],
        [66, 66],
        [11, 11],
        [64, 64],
        [25, 25],
        [67, 67],
        [54, 54],
        [80, 80],
        [40, 40],
        [68, 68],
        [12, 12],
        [26, 26],
        [81, 81],
        [55, 55],
        [69, 69],
        [82, 82],
        [41, 41],
        [13, 13],
        [83, 83],
        [80, 80],
        [70, 70],
        [27, 27],
        [56, 56],
        [84, 84],
        [96, 96],
        [14, 14],
        [71, 71],
        [97, 97],
        [42, 42],
        [85, 85],
        [57, 57],
        [98, 98],
        [28, 28],
        [86, 86],
        [99, 99],
        [96, 96],
        [72, 72],
        [43, 43],
        [100, 100],
        [58, 58],
        [29, 29],
        [112, 112],
        [87, 87],
        [113, 113],
        [73, 73],
        [112, 112],
        [101, 101],
        [44, 44],
        [30, 30],
        [114, 114],
        [59, 59],
        [102, 102],
        [88, 88],
        [115, 115],
        [74, 74],
        [128, 128],
        [116, 116],
        [45, 45],
        [103, 103],
        [89, 89],
        [60, 60],
        [129, 129],
        [117, 117],
        [130, 130],
        [131, 131],
        [104, 104],
        [75, 75],
        [46, 46],
        [118, 118],
        [128, 128],
        [90, 90],
        [61, 61],
        [132, 132],
        [105, 105],
        [144, 144],
        [119, 119],
        [145, 145],
        [133, 133],
        [76, 76],
        [146, 146],
        [120, 120],
        [91, 91],
        [134, 134],
        [147, 147],
        [62, 62],
        [106, 106],
        [135, 135],
        [121, 121],
        [92, 92],
        [148, 148],
        [144, 144],
        [77, 77],
        [149, 149],
        [136, 136],
        [107, 107],
        [160, 160],
        [161, 161],
        [150, 150],
        [122, 122],
        [78, 78],
        [137, 137],
        [162, 162],
        [151, 151],
        [93, 93],
        [163, 163],
        [108, 108],
        [164, 164],
        [152, 152],
        [123, 123],
        [138, 138],
        [160, 160],
        [165, 165],
        [94, 94],
        [176, 176],
        [166, 166],
        [109, 109],
        [153, 153],
        [177, 177],
        [124, 124],
        [178, 178],
        [139, 139],
        [167, 167],
        [154, 154],
        [110, 110],
        [179, 179],
        [176, 176],
        [180, 180],
        [168, 168],
        [140, 140],
        [125, 125],
        [181, 181],
        [192, 192],
        [193, 193],
        [155, 155],
        [182, 182],
        [169, 169],
        [194, 194],
        [126, 126],
        [141, 141],
        [195, 195],
        [183, 183],
        [192, 192],
        [196, 196],
        [156, 156],
        [170, 170],
        [142, 142],
        [184, 184],
        [197, 197],
        [208, 208],
        [198, 198],
        [209, 209],
        [171, 171],
        [157, 157],
        [185, 185],
        [210, 210],
        [208, 208],
        [211, 211],
        [199, 199],
        [224, 224],
        [158, 158],
        [212, 212],
        [224, 224],
        [186, 186],
        [200, 200],
        [172, 172],
        [225, 225],
        [213, 213],
        [214, 214],
        [226, 226],
        [201, 201],
        [227, 227],
        [187, 187],
        [240, 240],
        [215, 215],
        [173, 173],
        [228, 228],
        [241, 241],
        [202, 202],
        [242, 242],
        [216, 216],
        [229, 229],
        [174, 174],
        [188, 188],
        [243, 243],
        [230, 230],
        [203, 203],
        [217, 217],
        [231, 231],
        [244, 244],
        [218, 218],
        [245, 245],
        [189, 189],
        [232, 232],
        [204, 204],
        [190, 190],
        [246, 246],
        [233, 233],
        [247, 247],
        [219, 219],
        [205, 205],
        [248, 248],
        [234, 234],
        [220, 220],
        [206, 206],
        [249, 249],
        [235, 235],
        [221, 221],
        [250, 250],
        [222, 222],
        [236, 236],
        [237, 237],
        [251, 251],
        [238, 238],
        [252, 252],
        [253, 253],
        [254, 254],
        [0, 0]
    ];

pub static ROW_SCAN_16X16_NB: [[i16; 2]; 256] = [
        [0, 0],
        [16, 16],
        [0, 0],
        [32, 32],
        [1, 1],
        [48, 48],
        [17, 17],
        [1, 1],
        [64, 64],
        [2, 2],
        [33, 33],
        [80, 80],
        [18, 18],
        [2, 2],
        [49, 49],
        [3, 3],
        [96, 96],
        [34, 34],
        [65, 65],
        [19, 19],
        [3, 3],
        [112, 112],
        [50, 50],
        [4, 4],
        [81, 81],
        [35, 35],
        [66, 66],
        [4, 4],
        [128, 128],
        [20, 20],
        [51, 51],
        [97, 97],
        [82, 82],
        [5, 5],
        [36, 36],
        [144, 144],
        [67, 67],
        [113, 113],
        [21, 21],
        [52, 52],
        [5, 5],
        [98, 98],
        [160, 160],
        [83, 83],
        [37, 37],
        [6, 6],
        [68, 68],
        [129, 129],
        [22, 22],
        [53, 53],
        [114, 114],
        [6, 6],
        [99, 99],
        [176, 176],
        [84, 84],
        [38, 38],
        [7, 7],
        [69, 69],
        [145, 145],
        [130, 130],
        [115, 115],
        [23, 23],
        [54, 54],
        [192, 192],
        [100, 100],
        [7, 7],
        [85, 85],
        [161, 161],
        [39, 39],
        [70, 70],
        [8, 8],
        [146, 146],
        [131, 131],
        [116, 116],
        [55, 55],
        [208, 208],
        [101, 101],
        [24, 24],
        [86, 86],
        [8, 8],
        [132, 132],
        [40, 40],
        [71, 71],
        [177, 177],
        [147, 147],
        [224, 224],
        [117, 117],
        [162, 162],
        [9, 9],
        [102, 102],
        [56, 56],
        [25, 25],
        [87, 87],
        [148, 148],
        [9, 9],
        [133, 133],
        [72, 72],
        [118, 118],
        [193, 193],
        [163, 163],
        [41, 41],
        [103, 103],
        [178, 178],
        [10, 10],
        [57, 57],
        [149, 149],
        [134, 134],
        [88, 88],
        [26, 26],
        [119, 119],
        [10, 10],
        [164, 164],
        [104, 104],
        [73, 73],
        [209, 209],
        [179, 179],
        [42, 42],
        [11, 11],
        [194, 194],
        [135, 135],
        [165, 165],
        [150, 150],
        [58, 58],
        [27, 27],
        [89, 89],
        [11, 11],
        [120, 120],
        [74, 74],
        [43, 43],
        [225, 225],
        [105, 105],
        [12, 12],
        [180, 180],
        [151, 151],
        [195, 195],
        [136, 136],
        [28, 28],
        [166, 166],
        [121, 121],
        [59, 59],
        [12, 12],
        [210, 210],
        [90, 90],
        [106, 106],
        [44, 44],
        [181, 181],
        [75, 75],
        [152, 152],
        [13, 13],
        [167, 167],
        [137, 137],
        [13, 13],
        [60, 60],
        [196, 196],
        [122, 122],
        [29, 29],
        [91, 91],
        [14, 14],
        [182, 182],
        [76, 76],
        [211, 211],
        [153, 153],
        [14, 14],
        [107, 107],
        [138, 138],
        [45, 45],
        [226, 226],
        [168, 168],
        [197, 197],
        [123, 123],
        [30, 30],
        [61, 61],
        [15, 15],
        [92, 92],
        [154, 154],
        [183, 183],
        [169, 169],
        [108, 108],
        [212, 212],
        [77, 77],
        [139, 139],
        [198, 198],
        [46, 46],
        [124, 124],
        [227, 227],
        [62, 62],
        [31, 31],
        [184, 184],
        [93, 93],
        [170, 170],
        [155, 155],
        [185, 185],
        [78, 78],
        [47, 47],
        [199, 199],
        [213, 213],
        [140, 140],
        [63, 63],
        [109, 109],
        [125, 125],
        [94, 94],
        [200, 200],
        [171, 171],
        [156, 156],
        [228, 228],
        [186, 186],
        [214, 214],
        [201, 201],
        [79, 79],
        [141, 141],
        [110, 110],
        [229, 229],
        [95, 95],
        [126, 126],
        [215, 215],
        [172, 172],
        [111, 111],
        [142, 142],
        [202, 202],
        [157, 157],
        [216, 216],
        [230, 230],
        [217, 217],
        [187, 187],
        [127, 127],
        [231, 231],
        [158, 158],
        [173, 173],
        [143, 143],
        [203, 203],
        [188, 188],
        [232, 232],
        [218, 218],
        [233, 233],
        [159, 159],
        [174, 174],
        [204, 204],
        [189, 189],
        [234, 234],
        [219, 219],
        [175, 175],
        [205, 205],
        [235, 235],
        [220, 220],
        [190, 190],
        [236, 236],
        [206, 206],
        [191, 191],
        [221, 221],
        [207, 207],
        [237, 237],
        [222, 222],
        [238, 238],
        [223, 223],
        [239, 239],
        [0, 0]
    ];

pub static DEFAULT_SCAN_32X32_NB: [[i16; 2]; 1024] = [
        [0, 0],
        [0, 0],
        [1, 1],
        [32, 1],
        [32, 32],
        [2, 2],
        [33, 2],
        [64, 33],
        [3, 3],
        [64, 64],
        [34, 3],
        [65, 34],
        [4, 4],
        [35, 4],
        [96, 65],
        [66, 35],
        [96, 96],
        [97, 66],
        [67, 36],
        [36, 5],
        [5, 5],
        [128, 97],
        [98, 67],
        [6, 6],
        [128, 128],
        [68, 37],
        [37, 6],
        [129, 98],
        [99, 68],
        [160, 129],
        [130, 99],
        [38, 7],
        [69, 38],
        [7, 7],
        [100, 69],
        [161, 130],
        [131, 100],
        [160, 160],
        [70, 39],
        [39, 8],
        [8, 8],
        [101, 70],
        [162, 131],
        [132, 101],
        [192, 161],
        [71, 40],
        [192, 192],
        [102, 71],
        [40, 9],
        [163, 132],
        [9, 9],
        [193, 162],
        [133, 102],
        [164, 133],
        [72, 41],
        [103, 72],
        [134, 103],
        [224, 193],
        [41, 10],
        [194, 163],
        [10, 10],
        [224, 224],
        [165, 134],
        [225, 194],
        [195, 164],
        [73, 42],
        [104, 73],
        [135, 104],
        [42, 11],
        [11, 11],
        [166, 135],
        [196, 165],
        [226, 195],
        [256, 225],
        [74, 43],
        [105, 74],
        [136, 105],
        [227, 196],
        [43, 12],
        [197, 166],
        [167, 136],
        [257, 226],
        [256, 256],
        [12, 12],
        [228, 197],
        [75, 44],
        [106, 75],
        [198, 167],
        [137, 106],
        [258, 227],
        [168, 137],
        [288, 257],
        [44, 13],
        [229, 198],
        [259, 228],
        [199, 168],
        [107, 76],
        [13, 13],
        [169, 138],
        [138, 107],
        [288, 288],
        [289, 258],
        [76, 45],
        [230, 199],
        [260, 229],
        [45, 14],
        [200, 169],
        [139, 108],
        [290, 259],
        [108, 77],
        [231, 200],
        [320, 289],
        [261, 230],
        [170, 139],
        [77, 46],
        [291, 260],
        [14, 14],
        [321, 290],
        [201, 170],
        [262, 231],
        [320, 320],
        [171, 140],
        [292, 261],
        [232, 201],
        [140, 109],
        [322, 291],
        [109, 78],
        [46, 15],
        [202, 171],
        [263, 232],
        [233, 202],
        [293, 262],
        [352, 321],
        [323, 292],
        [15, 15],
        [78, 47],
        [203, 172],
        [264, 233],
        [294, 263],
        [324, 293],
        [172, 141],
        [353, 322],
        [141, 110],
        [234, 203],
        [352, 352],
        [47, 16],
        [295, 264],
        [110, 79],
        [265, 234],
        [354, 323],
        [325, 294],
        [79, 48],
        [16, 16],
        [204, 173],
        [235, 204],
        [173, 142],
        [355, 324],
        [384, 353],
        [326, 295],
        [142, 111],
        [296, 265],
        [266, 235],
        [356, 325],
        [385, 354],
        [111, 80],
        [48, 17],
        [327, 296],
        [297, 266],
        [205, 174],
        [384, 384],
        [236, 205],
        [357, 326],
        [386, 355],
        [80, 49],
        [174, 143],
        [17, 17],
        [328, 297],
        [358, 327],
        [387, 356],
        [298, 267],
        [329, 298],
        [388, 357],
        [112, 81],
        [416, 385],
        [237, 206],
        [359, 328],
        [49, 18],
        [206, 175],
        [417, 386],
        [389, 358],
        [330, 299],
        [18, 18],
        [416, 416],
        [360, 329],
        [81, 50],
        [418, 387],
        [390, 359],
        [238, 207],
        [50, 19],
        [361, 330],
        [419, 388],
        [113, 82],
        [448, 417],
        [448, 448],
        [420, 389],
        [82, 51],
        [362, 331],
        [449, 418],
        [421, 390],
        [480, 480],
        [450, 419],
        [422, 391],
        [114, 83],
        [451, 420],
        [480, 449],
        [452, 421],
        [481, 450],
        [453, 422],
        [512, 512],
        [482, 451],
        [454, 423],
        [512, 481],
        [483, 452],
        [513, 482],
        [484, 453],
        [514, 483],
        [485, 454],
        [544, 513],
        [544, 544],
        [486, 455],
        [545, 514],
        [546, 515],
        [576, 576],
        [576, 545],
        [577, 546],
        [578, 547],
        [608, 577],
        [609, 578],
        [610, 579],
        [19, 19],
        [143, 112],
        [267, 236],
        [391, 360],
        [515, 484],
        [608, 608],
        [20, 20],
        [51, 20],
        [144, 113],
        [175, 144],
        [268, 237],
        [299, 268],
        [392, 361],
        [423, 392],
        [516, 485],
        [547, 516],
        [640, 609],
        [640, 640],
        [21, 21],
        [52, 21],
        [83, 52],
        [145, 114],
        [176, 145],
        [207, 176],
        [269, 238],
        [300, 269],
        [331, 300],
        [393, 362],
        [424, 393],
        [455, 424],
        [517, 486],
        [548, 517],
        [579, 548],
        [641, 610],
        [672, 641],
        [672, 672],
        [22, 22],
        [53, 22],
        [84, 53],
        [115, 84],
        [146, 115],
        [177, 146],
        [208, 177],
        [239, 208],
        [270, 239],
        [301, 270],
        [332, 301],
        [363, 332],
        [394, 363],
        [425, 394],
        [456, 425],
        [487, 456],
        [518, 487],
        [549, 518],
        [580, 549],
        [611, 580],
        [642, 611],
        [673, 642],
        [704, 673],
        [704, 704],
        [54, 23],
        [85, 54],
        [116, 85],
        [178, 147],
        [209, 178],
        [240, 209],
        [302, 271],
        [333, 302],
        [364, 333],
        [426, 395],
        [457, 426],
        [488, 457],
        [550, 519],
        [581, 550],
        [612, 581],
        [674, 643],
        [705, 674],
        [736, 705],
        [86, 55],
        [117, 86],
        [210, 179],
        [241, 210],
        [334, 303],
        [365, 334],
        [458, 427],
        [489, 458],
        [582, 551],
        [613, 582],
        [706, 675],
        [737, 706],
        [118, 87],
        [242, 211],
        [366, 335],
        [490, 459],
        [614, 583],
        [738, 707],
        [23, 23],
        [147, 116],
        [271, 240],
        [395, 364],
        [519, 488],
        [643, 612],
        [736, 736],
        [24, 24],
        [55, 24],
        [148, 117],
        [179, 148],
        [272, 241],
        [303, 272],
        [396, 365],
        [427, 396],
        [520, 489],
        [551, 520],
        [644, 613],
        [675, 644],
        [768, 737],
        [768, 768],
        [25, 25],
        [56, 25],
        [87, 56],
        [149, 118],
        [180, 149],
        [211, 180],
        [273, 242],
        [304, 273],
        [335, 304],
        [397, 366],
        [428, 397],
        [459, 428],
        [521, 490],
        [552, 521],
        [583, 552],
        [645, 614],
        [676, 645],
        [707, 676],
        [769, 738],
        [800, 769],
        [800, 800],
        [26, 26],
        [57, 26],
        [88, 57],
        [119, 88],
        [150, 119],
        [181, 150],
        [212, 181],
        [243, 212],
        [274, 243],
        [305, 274],
        [336, 305],
        [367, 336],
        [398, 367],
        [429, 398],
        [460, 429],
        [491, 460],
        [522, 491],
        [553, 522],
        [584, 553],
        [615, 584],
        [646, 615],
        [677, 646],
        [708, 677],
        [739, 708],
        [770, 739],
        [801, 770],
        [832, 801],
        [832, 832],
        [58, 27],
        [89, 58],
        [120, 89],
        [182, 151],
        [213, 182],
        [244, 213],
        [306, 275],
        [337, 306],
        [368, 337],
        [430, 399],
        [461, 430],
        [492, 461],
        [554, 523],
        [585, 554],
        [616, 585],
        [678, 647],
        [709, 678],
        [740, 709],
        [802, 771],
        [833, 802],
        [864, 833],
        [90, 59],
        [121, 90],
        [214, 183],
        [245, 214],
        [338, 307],
        [369, 338],
        [462, 431],
        [493, 462],
        [586, 555],
        [617, 586],
        [710, 679],
        [741, 710],
        [834, 803],
        [865, 834],
        [122, 91],
        [246, 215],
        [370, 339],
        [494, 463],
        [618, 587],
        [742, 711],
        [866, 835],
        [27, 27],
        [151, 120],
        [275, 244],
        [399, 368],
        [523, 492],
        [647, 616],
        [771, 740],
        [864, 864],
        [28, 28],
        [59, 28],
        [152, 121],
        [183, 152],
        [276, 245],
        [307, 276],
        [400, 369],
        [431, 400],
        [524, 493],
        [555, 524],
        [648, 617],
        [679, 648],
        [772, 741],
        [803, 772],
        [896, 865],
        [896, 896],
        [29, 29],
        [60, 29],
        [91, 60],
        [153, 122],
        [184, 153],
        [215, 184],
        [277, 246],
        [308, 277],
        [339, 308],
        [401, 370],
        [432, 401],
        [463, 432],
        [525, 494],
        [556, 525],
        [587, 556],
        [649, 618],
        [680, 649],
        [711, 680],
        [773, 742],
        [804, 773],
        [835, 804],
        [897, 866],
        [928, 897],
        [928, 928],
        [30, 30],
        [61, 30],
        [92, 61],
        [123, 92],
        [154, 123],
        [185, 154],
        [216, 185],
        [247, 216],
        [278, 247],
        [309, 278],
        [340, 309],
        [371, 340],
        [402, 371],
        [433, 402],
        [464, 433],
        [495, 464],
        [526, 495],
        [557, 526],
        [588, 557],
        [619, 588],
        [650, 619],
        [681, 650],
        [712, 681],
        [743, 712],
        [774, 743],
        [805, 774],
        [836, 805],
        [867, 836],
        [898, 867],
        [929, 898],
        [960, 929],
        [960, 960],
        [62, 31],
        [93, 62],
        [124, 93],
        [186, 155],
        [217, 186],
        [248, 217],
        [310, 279],
        [341, 310],
        [372, 341],
        [434, 403],
        [465, 434],
        [496, 465],
        [558, 527],
        [589, 558],
        [620, 589],
        [682, 651],
        [713, 682],
        [744, 713],
        [806, 775],
        [837, 806],
        [868, 837],
        [930, 899],
        [961, 930],
        [992, 961],
        [94, 63],
        [125, 94],
        [218, 187],
        [249, 218],
        [342, 311],
        [373, 342],
        [466, 435],
        [497, 466],
        [590, 559],
        [621, 590],
        [714, 683],
        [745, 714],
        [838, 807],
        [869, 838],
        [962, 931],
        [993, 962],
        [126, 95],
        [250, 219],
        [374, 343],
        [498, 467],
        [622, 591],
        [746, 715],
        [870, 839],
        [994, 963],
        [155, 124],
        [279, 248],
        [403, 372],
        [527, 496],
        [651, 620],
        [775, 744],
        [899, 868],
        [156, 125],
        [187, 156],
        [280, 249],
        [311, 280],
        [404, 373],
        [435, 404],
        [528, 497],
        [559, 528],
        [652, 621],
        [683, 652],
        [776, 745],
        [807, 776],
        [900, 869],
        [931, 900],
        [157, 126],
        [188, 157],
        [219, 188],
        [281, 250],
        [312, 281],
        [343, 312],
        [405, 374],
        [436, 405],
        [467, 436],
        [529, 498],
        [560, 529],
        [591, 560],
        [653, 622],
        [684, 653],
        [715, 684],
        [777, 746],
        [808, 777],
        [839, 808],
        [901, 870],
        [932, 901],
        [963, 932],
        [158, 127],
        [189, 158],
        [220, 189],
        [251, 220],
        [282, 251],
        [313, 282],
        [344, 313],
        [375, 344],
        [406, 375],
        [437, 406],
        [468, 437],
        [499, 468],
        [530, 499],
        [561, 530],
        [592, 561],
        [623, 592],
        [654, 623],
        [685, 654],
        [716, 685],
        [747, 716],
        [778, 747],
        [809, 778],
        [840, 809],
        [871, 840],
        [902, 871],
        [933, 902],
        [964, 933],
        [995, 964],
        [190, 159],
        [221, 190],
        [252, 221],
        [314, 283],
        [345, 314],
        [376, 345],
        [438, 407],
        [469, 438],
        [500, 469],
        [562, 531],
        [593, 562],
        [624, 593],
        [686, 655],
        [717, 686],
        [748, 717],
        [810, 779],
        [841, 810],
        [872, 841],
        [934, 903],
        [965, 934],
        [996, 965],
        [222, 191],
        [253, 222],
        [346, 315],
        [377, 346],
        [470, 439],
        [501, 470],
        [594, 563],
        [625, 594],
        [718, 687],
        [749, 718],
        [842, 811],
        [873, 842],
        [966, 935],
        [997, 966],
        [254, 223],
        [378, 347],
        [502, 471],
        [626, 595],
        [750, 719],
        [874, 843],
        [998, 967],
        [283, 252],
        [407, 376],
        [531, 500],
        [655, 624],
        [779, 748],
        [903, 872],
        [284, 253],
        [315, 284],
        [408, 377],
        [439, 408],
        [532, 501],
        [563, 532],
        [656, 625],
        [687, 656],
        [780, 749],
        [811, 780],
        [904, 873],
        [935, 904],
        [285, 254],
        [316, 285],
        [347, 316],
        [409, 378],
        [440, 409],
        [471, 440],
        [533, 502],
        [564, 533],
        [595, 564],
        [657, 626],
        [688, 657],
        [719, 688],
        [781, 750],
        [812, 781],
        [843, 812],
        [905, 874],
        [936, 905],
        [967, 936],
        [286, 255],
        [317, 286],
        [348, 317],
        [379, 348],
        [410, 379],
        [441, 410],
        [472, 441],
        [503, 472],
        [534, 503],
        [565, 534],
        [596, 565],
        [627, 596],
        [658, 627],
        [689, 658],
        [720, 689],
        [751, 720],
        [782, 751],
        [813, 782],
        [844, 813],
        [875, 844],
        [906, 875],
        [937, 906],
        [968, 937],
        [999, 968],
        [318, 287],
        [349, 318],
        [380, 349],
        [442, 411],
        [473, 442],
        [504, 473],
        [566, 535],
        [597, 566],
        [628, 597],
        [690, 659],
        [721, 690],
        [752, 721],
        [814, 783],
        [845, 814],
        [876, 845],
        [938, 907],
        [969, 938],
        [1000, 969],
        [350, 319],
        [381, 350],
        [474, 443],
        [505, 474],
        [598, 567],
        [629, 598],
        [722, 691],
        [753, 722],
        [846, 815],
        [877, 846],
        [970, 939],
        [1001, 970],
        [382, 351],
        [506, 475],
        [630, 599],
        [754, 723],
        [878, 847],
        [1002, 971],
        [411, 380],
        [535, 504],
        [659, 628],
        [783, 752],
        [907, 876],
        [412, 381],
        [443, 412],
        [536, 505],
        [567, 536],
        [660, 629],
        [691, 660],
        [784, 753],
        [815, 784],
        [908, 877],
        [939, 908],
        [413, 382],
        [444, 413],
        [475, 444],
        [537, 506],
        [568, 537],
        [599, 568],
        [661, 630],
        [692, 661],
        [723, 692],
        [785, 754],
        [816, 785],
        [847, 816],
        [909, 878],
        [940, 909],
        [971, 940],
        [414, 383],
        [445, 414],
        [476, 445],
        [507, 476],
        [538, 507],
        [569, 538],
        [600, 569],
        [631, 600],
        [662, 631],
        [693, 662],
        [724, 693],
        [755, 724],
        [786, 755],
        [817, 786],
        [848, 817],
        [879, 848],
        [910, 879],
        [941, 910],
        [972, 941],
        [1003, 972],
        [446, 415],
        [477, 446],
        [508, 477],
        [570, 539],
        [601, 570],
        [632, 601],
        [694, 663],
        [725, 694],
        [756, 725],
        [818, 787],
        [849, 818],
        [880, 849],
        [942, 911],
        [973, 942],
        [1004, 973],
        [478, 447],
        [509, 478],
        [602, 571],
        [633, 602],
        [726, 695],
        [757, 726],
        [850, 819],
        [881, 850],
        [974, 943],
        [1005, 974],
        [510, 479],
        [634, 603],
        [758, 727],
        [882, 851],
        [1006, 975],
        [539, 508],
        [663, 632],
        [787, 756],
        [911, 880],
        [540, 509],
        [571, 540],
        [664, 633],
        [695, 664],
        [788, 757],
        [819, 788],
        [912, 881],
        [943, 912],
        [541, 510],
        [572, 541],
        [603, 572],
        [665, 634],
        [696, 665],
        [727, 696],
        [789, 758],
        [820, 789],
        [851, 820],
        [913, 882],
        [944, 913],
        [975, 944],
        [542, 511],
        [573, 542],
        [604, 573],
        [635, 604],
        [666, 635],
        [697, 666],
        [728, 697],
        [759, 728],
        [790, 759],
        [821, 790],
        [852, 821],
        [883, 852],
        [914, 883],
        [945, 914],
        [976, 945],
        [1007, 976],
        [574, 543],
        [605, 574],
        [636, 605],
        [698, 667],
        [729, 698],
        [760, 729],
        [822, 791],
        [853, 822],
        [884, 853],
        [946, 915],
        [977, 946],
        [1008, 977],
        [606, 575],
        [637, 606],
        [730, 699],
        [761, 730],
        [854, 823],
        [885, 854],
        [978, 947],
        [1009, 978],
        [638, 607],
        [762, 731],
        [886, 855],
        [1010, 979],
        [667, 636],
        [791, 760],
        [915, 884],
        [668, 637],
        [699, 668],
        [792, 761],
        [823, 792],
        [916, 885],
        [947, 916],
        [669, 638],
        [700, 669],
        [731, 700],
        [793, 762],
        [824, 793],
        [855, 824],
        [917, 886],
        [948, 917],
        [979, 948],
        [670, 639],
        [701, 670],
        [732, 701],
        [763, 732],
        [794, 763],
        [825, 794],
        [856, 825],
        [887, 856],
        [918, 887],
        [949, 918],
        [980, 949],
        [1011, 980],
        [702, 671],
        [733, 702],
        [764, 733],
        [826, 795],
        [857, 826],
        [888, 857],
        [950, 919],
        [981, 950],
        [1012, 981],
        [734, 703],
        [765, 734],
        [858, 827],
        [889, 858],
        [982, 951],
        [1013, 982],
        [766, 735],
        [890, 859],
        [1014, 983],
        [795, 764],
        [919, 888],
        [796, 765],
        [827, 796],
        [920, 889],
        [951, 920],
        [797, 766],
        [828, 797],
        [859, 828],
        [921, 890],
        [952, 921],
        [983, 952],
        [798, 767],
        [829, 798],
        [860, 829],
        [891, 860],
        [922, 891],
        [953, 922],
        [984, 953],
        [1015, 984],
        [830, 799],
        [861, 830],
        [892, 861],
        [954, 923],
        [985, 954],
        [1016, 985],
        [862, 831],
        [893, 862],
        [986, 955],
        [1017, 986],
        [894, 863],
        [1018, 987],
        [923, 892],
        [924, 893],
        [955, 924],
        [925, 894],
        [956, 925],
        [987, 956],
        [926, 895],
        [957, 926],
        [988, 957],
        [1019, 988],
        [958, 927],
        [989, 958],
        [1020, 989],
        [990, 959],
        [1021, 990],
        [1022, 991],
        [0, 0]
    ];

pub static INTRA_TXFM_TYPE: [TxfmType; 14] = [
    TxfmType::ADST_DCT,
    TxfmType::DCT_ADST,
    TxfmType::DCT_DCT,
    TxfmType::DCT_DCT,
    TxfmType::ADST_ADST,
    TxfmType::ADST_DCT,
    TxfmType::DCT_ADST,
    TxfmType::ADST_DCT,
    TxfmType::DCT_ADST,
    TxfmType::ADST_ADST,
    TxfmType::DCT_DCT,
    TxfmType::DCT_DCT,
    TxfmType::DCT_DCT,
    TxfmType::DCT_DCT,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vp9block_setctx_2d_smoke() {
        let mut buf = [0u8; 32];
        setctx_2d(&mut buf, 8, 4, 4, 0x5a);
        for y in 0..4 {
            assert_eq!(&buf[y * 8..y * 8 + 4], &[0x5a, 0x5a, 0x5a, 0x5a]);
        }
    }

    #[test]
    fn vp9block_range_coder_smoke() {
        // Deterministic: the same buffer always decodes to the same bits.
        let data = [0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0];
        let mut a = VpxRangeCoder::new(&data, 0, data.len()).unwrap();
        let mut b = VpxRangeCoder::new(&data, 0, data.len()).unwrap();
        for _ in 0..24 {
            let x = a.get_prob(128);
            let y = b.get_prob(128);
            assert_eq!(x, y);
            assert!(x == 0 || x == 1);
        }
    }

    #[test]
    fn vp9block_context_new_sizes() {
        let ctx = Vp9Context::new(8, 8, 1, 1);
        assert_eq!(ctx.cols, 8);
        assert_eq!(ctx.above_mode_ctx.len(), 16);
        assert_eq!(ctx.seg_map.len(), 64);
        assert_eq!(ctx.mv.len(), 64);
    }

    #[test]
    fn vp9block_mask_edges_smoke() {
        let mut mask = [[[0u8; 4]; 8]; 2];
        mask_edges(&mut mask, 0, 0, 0, 0, 8, 8, 0, 0, TX_4X4, false);
        assert!(mask[0][0].iter().any(|&v| v != 0));
    }

    #[test]
    fn vp9block_decode_coeffs_smoke() {
        // Keyframe, TX_4X4, 8x8 frame: decode a tiny coefficient stream.
        let mut ctx = Vp9Context::new(8, 8, 1, 1);
        ctx.h.keyframe = true;
        ctx.h.txfmmode = TX_4X4;
        ctx.h.lossless = false;
        let data = [0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc];
        let mut c = VpxRangeCoder::new(&data, 0, data.len()).unwrap();
        let mut td = TileData::default();
        td.b.bs = BS_8x8;
        td.b.tx = TX_4X4;
        td.b.uvtx = TX_4X4;
        td.b.intra = 1;
        td.b.seg_id = 0;
        let r = decode_coeffs(&mut ctx, &mut c, &mut td, true);
        assert!(r == 0 || r == 1);
    }

    #[test]
    fn vp9block_decode_block_smoke() {
        // pass == 1: mode + coefficient parsing, then early return (no recon).
        let mut ctx = Vp9Context::new(8, 8, 1, 1);
        ctx.h.keyframe = true;
        ctx.h.txfmmode = TX_4X4;
        ctx.pass = 1;
        let data = [0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc];
        let mut c = VpxRangeCoder::new(&data, 0, data.len()).unwrap();
        let mut td = TileData::default();
        let mut lflvl = Vp9Filter::default();
        ff_vp9_decode_block(
            &mut ctx,
            &mut c,
            &mut td,
            0,
            0,
            &mut lflvl,
            0,
            0,
            BL_8X8,
            PARTITION_NONE,
        );
        assert_eq!((td.row, td.col), (0, 0));
    }
}




