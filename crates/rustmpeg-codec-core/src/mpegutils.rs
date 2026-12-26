//! `libavcodec/mpegutils.h` constants/macros (pure CPU, no deps).

pub const PICT_TOP_FIELD: i32 = 1;
pub const PICT_BOTTOM_FIELD: i32 = 2;
pub const PICT_FRAME: i32 = 3;

pub const MAX_MB_BYTES: i32 = (30 * 16 * 16 * 3 / 8 + 120) as i32;

pub const MB_TYPE_INTRA4x4: u32   = 1 << 0;
pub const MB_TYPE_INTRA16x16: u32 = 1 << 1;
pub const MB_TYPE_INTRA_PCM: u32  = 1 << 2;
pub const MB_TYPE_16X16: u32      = 1 << 3;
pub const MB_TYPE_16X8: u32       = 1 << 4;
pub const MB_TYPE_8X16: u32       = 1 << 5;
pub const MB_TYPE_8X8: u32        = 1 << 6;
pub const MB_TYPE_INTERLACED: u32 = 1 << 7;
pub const MB_TYPE_DIRECT2: u32    = 1 << 8;
pub const MB_TYPE_CODEC_SPECIFIC: u32 = 1 << 9;
pub const MB_TYPE_CBP: u32        = 1 << 10;
pub const MB_TYPE_QUANT: u32      = 1 << 11;
pub const MB_TYPE_FORWARD_MV: u32 = 1 << 12;
pub const MB_TYPE_BACKWARD_MV: u32 = 1 << 13;
pub const MB_TYPE_BIDIR_MV: u32   = MB_TYPE_FORWARD_MV | MB_TYPE_BACKWARD_MV;
pub const MB_TYPE_P0L0: u32       = 1 << 12;
pub const MB_TYPE_P1L0: u32       = 1 << 13;
pub const MB_TYPE_P0L1: u32       = 1 << 14;
pub const MB_TYPE_P1L1: u32       = 1 << 15;
pub const MB_TYPE_L0: u32         = MB_TYPE_P0L0 | MB_TYPE_P1L0;
pub const MB_TYPE_L1: u32         = MB_TYPE_P0L1 | MB_TYPE_P1L1;
pub const MB_TYPE_L0L1: u32       = MB_TYPE_L0 | MB_TYPE_L1;
pub const MB_TYPE_GMC: u32        = 1 << 16;
pub const MB_TYPE_SKIP: u32       = 1 << 17;
pub const MB_TYPE_ACPRED: u32     = 1 << 18;
pub const MB_TYPE_INTRA: u32      = MB_TYPE_INTRA4x4;

#[inline(always)] pub const fn is_intra4x4(a: u32) -> bool { a & MB_TYPE_INTRA4x4 != 0 }
#[inline(always)] pub const fn is_intra16x16(a: u32) -> bool { a & MB_TYPE_INTRA16x16 != 0 }
#[inline(always)] pub const fn is_pcm(a: u32) -> bool { a & MB_TYPE_INTRA_PCM != 0 }
#[inline(always)] pub const fn is_intra(a: u32) -> bool { a & 7 != 0 }
#[inline(always)] pub const fn is_inter(a: u32) -> bool { a & (MB_TYPE_16X16 | MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_8X8) != 0 }
#[inline(always)] pub const fn is_skip(a: u32) -> bool { a & MB_TYPE_SKIP != 0 }
#[inline(always)] pub const fn is_intra_pcm(a: u32) -> bool { a & MB_TYPE_INTRA_PCM != 0 }
#[inline(always)] pub const fn is_interlaced(a: u32) -> bool { a & MB_TYPE_INTERLACED != 0 }
#[inline(always)] pub const fn is_direct(a: u32) -> bool { a & MB_TYPE_DIRECT2 != 0 }
#[inline(always)] pub const fn is_gmc(a: u32) -> bool { a & MB_TYPE_GMC != 0 }
#[inline(always)] pub const fn is_16x16(a: u32) -> bool { a & MB_TYPE_16X16 != 0 }
#[inline(always)] pub const fn is_16x8(a: u32) -> bool { a & MB_TYPE_16X8 != 0 }
#[inline(always)] pub const fn is_8x16(a: u32) -> bool { a & MB_TYPE_8X16 != 0 }
#[inline(always)] pub const fn is_8x8(a: u32) -> bool { a & MB_TYPE_8X8 != 0 }
#[inline(always)] pub const fn is_acpred(a: u32) -> bool { a & MB_TYPE_ACPRED != 0 }
#[inline(always)] pub const fn is_quant(a: u32) -> bool { a & MB_TYPE_QUANT != 0 }
#[inline(always)] pub const fn has_cbp(a: u32) -> bool { a & MB_TYPE_CBP != 0 }
#[inline(always)] pub const fn has_forward_mv(a: u32) -> bool { a & MB_TYPE_FORWARD_MV != 0 }
#[inline(always)] pub const fn has_backward_mv(a: u32) -> bool { a & MB_TYPE_BACKWARD_MV != 0 }
#[inline(always)] pub const fn has_mv(a: u32, dir: u32) -> bool { a & (MB_TYPE_FORWARD_MV << dir) != 0 }

// dir mapping used by ff_print_debug_info2-style helpers (H.264: L0/L1, MPEG: FWD/BWD).
pub const MV_DIR_FORWARD: u32 = 1;
pub const MV_DIR_BACKWARD: u32 = 2;
#[inline(always)] pub const fn mb_type_mv_2_mv_dir(a: u32) -> u32 { (a >> 12) & (MV_DIR_FORWARD | MV_DIR_BACKWARD) }
