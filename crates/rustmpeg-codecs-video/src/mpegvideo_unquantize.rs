//! `libavcodec/mpegvideo_unquantize.c` + `libavcodec/mpegvideo_unquantize.h`
//! (FFmpeg release/9.1) — literal safe-Rust port.
//!
//! # Coverage
//!
//! * [`ff_init_scantable`] — build a [`ScanTable`] (permutated + raster_end)
//!   from a DCT permutation and a source scan order.
//! * [`dct_unquantize_mpeg1_intra_c`], [`dct_unquantize_mpeg1_inter_c`] —
//!   MPEG-1/2 intra / inter dequantizers (the `_c` C fallbacks).
//! * [`dct_unquantize_mpeg2_intra_c`], [`dct_unquantize_mpeg2_intra_bitexact`],
//!   [`dct_unquantize_mpeg2_inter_c`] — MPEG-2 dequantizers, with and
//!   without the `bitexact` parity-bit finalisation.
//! * [`dct_unquantize_h263_intra_c`], [`dct_unquantize_h263_inter_c`] —
//!   H.263 / MPEG-4 / MSMPEG4 dequantizers (AIC-aware).
//! * [`MPVUnquantDSPContext`] with the six C function pointers and
//!   [`ff_mpv_unquantize_init`].
//!
//! # Mapping onto the local model
//!
//! C passes `const MPVContext *s` (`MpegEncContext`) and a
//! `int16_t block[64]`. The Rust port takes `&MpegEncContext` and
//! `&mut [i16; 64]`. [`MpegEncContext`] is the *subset* of upstream
//! `mpegvideo.h` that this file reads (the crate convention for
//! context-dependent C files, see `mpeg_er.rs` / `mpeg4videoenc.rs`);
//! [`MPVContext`] is a type alias for it, mirroring the C typedef.
//!
//! All integer arithmetic is 32-bit two's-complement **wrapping**
//! (`wrapping_*`), matching the C `int` expressions as compiled for the
//! oracle (`gcc -O2 -fwrapv`). C signed overflow is UB, but FFmpeg's
//! practical/x86 behaviour is wrapping and the oracle harness is built with
//! `-fwrapv`; the Rust port reproduces that for *all* inputs, including
//! quantiser matrices up to 65535 where `level * qscale * matrix` exceeds
//! `i32::MAX`.
//!
//! # Traps
//!
//! * Every dequantizer except `dct_unquantize_h263_inter_c` indexes the
//!   block through `s->intra_scantable.permutated` — **including the
//!   `_inter` variants**. Only `dct_unquantize_h263_inter_c` uses
//!   `s->inter_scantable.raster_end` (and it indexes the block *directly*,
//!   not through `permutated`). This is upstream behaviour, not a typo.
//! * `dct_unquantize_h263_intra_c` / `_inter_c` index the block **directly**
//!   (`block[i]`, raster order), never through the scantable permutation.
//! * `dct_unquantize_mpeg1_intra_c` and the MPEG-2 intra variants multiply
//!   `block[0]` by the DC scale *before* the coefficient loop, even when
//!   `block_last_index[n] == -1` (empty block).
//! * `dct_unquantize_mpeg1_intra_c` / `_inter_c` round the magnitude to odd
//!   with `(level - 1) | 1`; the MPEG-2 variants do not.
//! * `dct_unquantize_mpeg2_intra_bitexact` / `_inter_c` accumulate
//!   `sum = -1 + block[0] + Σ level` and finally `block[63] ^= sum & 1`
//!   (parity bit), even when `block[63]` was zero.
//! * `dct_unquantize_mpeg2_*` with `q_scale_type != 0` indexes
//!   [`MPEG2_NON_LINEAR_QSCALE`] (32 entries) with `qscale`; `qscale` must
//!   then be in `0..=31`. With `q_scale_type == 0` the port does
//!   `qscale <<= 1` (wrapping).
//! * `dct_unquantize_h263_intra_c`: `av_assert2(block_last_index[n] >= 0 ||
//!   h263_aic)`. With `ac_pred == 0` the coefficient count is
//!   `intra_scantable.raster_end[block_last_index[n]]`; with `ac_pred != 0`
//!   it is forced to 63. With `h263_aic != 0` the DC scale is *not* applied
//!   and `qadd = 0`.
//! * `dct_unquantize_h263_intra_c` / `_inter_c` compute
//!   `qmul = qscale << 1`, `qadd = (qscale - 1) | 1` and then
//!   `level * qmul ± qadd` (sign of `level` selects the operator).
//!
//! # Documented limits
//!
//! * The architecture-specific overrides (`ff_mpv_unquantize_init_{neon,arm,
//!   ppc,riscv,x86,mips}`) are **not** ported; SIMD kernels belong to
//!   `rustmpeg-simd`. [`ff_mpv_unquantize_init`] installs the C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs. On non-MIPS builds the C preprocessor drops the
//!   `q_scale_type` argument of `ff_mpv_unquantize_init` (it is only
//!   consumed by the MIPS override); the Rust port keeps the 3-argument
//!   signature and ignores it.
//! * `av_assert2` is compiled out of default FFmpeg builds (`ASSERT_LEVEL
//!   == 0`); the Rust port keeps the two conditions as `debug_assert!`.
//! * C does not bounds-check. The Rust port panics (safe Rust) where C
//!   would read out of bounds: `n` outside `0..=11`, `block_last_index[n]`
//!   outside `0..=63` (except the `h263_aic && ac_pred` case), a
//!   `q_scale_type != 0` qscale outside `0..=31`, or a scan table that is
//!   not a permutation of `0..=63`. Callers in the decoder always satisfy
//!   these.
//! * `dct_unquantize_h263_intra_c` with `h263_aic != 0`, `ac_pred == 0`
//!   and `block_last_index[n] < 0` reads `raster_end[-1]` in C (undefined
//!   behaviour); the Rust port panics on the negative index. The upstream
//!   `av_assert2` permits the combination, but no caller produces it.
//! * `MpegEncContext::default()` zero-fills every field; real callers
//!   initialise the DC scales, matrices and scantables first.
//! * [`ScanTable::default`] is a Rust convenience (C has no default);
//!   callers must run [`ff_init_scantable`] before use.

// The C implementation intentionally mixes signed/unsigned and casts; every
// cast below reproduces those exact semantics.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_late_init,
    clippy::similar_names
)]

use crate::mathtables::FF_ZIGZAG_DIRECT;

/// `ff_mpeg2_non_linear_qscale` (mpegvideodata.c), re-exported from
/// [`crate::mpeg12enc_tables`]. Indexed by `qscale` when
/// `MpegEncContext::q_scale_type != 0`.
pub use crate::mpeg12enc_tables::MPEG2_NON_LINEAR_QSCALE;

/// `ScanTable` (mpegvideo.h).
#[derive(Clone, Copy)]
pub struct ScanTable {
    /// Source scan order (set by [`ff_init_scantable`]).
    pub scantable: &'static [u8; 64],
    /// `permutation[src_scantable[i]]`.
    pub permutated: [u8; 64],
    /// Running maximum of `permutated[0..=i]`.
    pub raster_end: [u8; 64],
}

impl Default for ScanTable {
    fn default() -> Self {
        Self {
            scantable: &FF_ZIGZAG_DIRECT,
            permutated: [0; 64],
            raster_end: [0; 64],
        }
    }
}

/// `MpegEncContext` (mpegvideo.h) — the subset read by
/// `mpegvideo_unquantize.c`.
///
/// `Default` is manual because `[u16; 64]` does not implement `Default`
/// (arrays larger than 32 elements do not).
#[derive(Clone)]
pub struct MpegEncContext {
    pub y_dc_scale: i32,
    pub c_dc_scale: i32,
    pub ac_pred: i32,
    pub block_last_index: [i32; 12],
    pub h263_aic: i32,
    pub inter_scantable: ScanTable,
    pub intra_scantable: ScanTable,
    pub q_scale_type: i32,
    pub intra_matrix: [u16; 64],
    pub inter_matrix: [u16; 64],
}

impl Default for MpegEncContext {
    fn default() -> Self {
        Self {
            y_dc_scale: 0,
            c_dc_scale: 0,
            ac_pred: 0,
            block_last_index: [0; 12],
            h263_aic: 0,
            inter_scantable: ScanTable::default(),
            intra_scantable: ScanTable::default(),
            q_scale_type: 0,
            intra_matrix: [0; 64],
            inter_matrix: [0; 64],
        }
    }
}

/// `typedef struct MpegEncContext MPVContext;` (mpegvideo.h).
pub type MPVContext = MpegEncContext;

/// The six dequantizer function pointers (`mpegvideo_unquantize.h`).
pub type DctUnquantizeFunc = fn(&MpegEncContext, &mut [i16; 64], i32, i32);

/// `MPVUnquantDSPContext` (mpegvideo_unquantize.h).
#[derive(Clone, Copy)]
pub struct MPVUnquantDSPContext {
    pub dct_unquantize_h263_intra: DctUnquantizeFunc,
    pub dct_unquantize_h263_inter: DctUnquantizeFunc,
    pub dct_unquantize_mpeg1_intra: DctUnquantizeFunc,
    pub dct_unquantize_mpeg1_inter: DctUnquantizeFunc,
    pub dct_unquantize_mpeg2_intra: DctUnquantizeFunc,
    pub dct_unquantize_mpeg2_inter: DctUnquantizeFunc,
}

impl Default for MPVUnquantDSPContext {
    fn default() -> Self {
        let mut c = Self {
            dct_unquantize_h263_intra: dct_unquantize_h263_intra_c,
            dct_unquantize_h263_inter: dct_unquantize_h263_inter_c,
            dct_unquantize_mpeg1_intra: dct_unquantize_mpeg1_intra_c,
            dct_unquantize_mpeg1_inter: dct_unquantize_mpeg1_inter_c,
            dct_unquantize_mpeg2_intra: dct_unquantize_mpeg2_intra_c,
            dct_unquantize_mpeg2_inter: dct_unquantize_mpeg2_inter_c,
        };
        ff_mpv_unquantize_init(&mut c, false, 0);
        c
    }
}

/// `ff_init_scantable` (mpegvideo_unquantize.c).
///
/// # Panics
///
/// Panics if `src_scantable` contains a value `>= 64` (C reads
/// `permutation[j]` out of bounds).
pub fn ff_init_scantable(
    permutation: &[u8; 64],
    st: &mut ScanTable,
    src_scantable: &'static [u8; 64],
) {
    st.scantable = src_scantable;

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

/// `dct_unquantize_mpeg1_intra_c` (static in C; exposed for the oracle).
///
/// # Panics
///
/// Panics if `n` is outside `0..=11`, if `block_last_index[n]` is outside
/// `0..=63`, or if the intra scantable is not a permutation of `0..=63`.
pub fn dct_unquantize_mpeg1_intra_c(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    let n_coeffs = s.block_last_index[n as usize];

    block[0] = (block[0] as i32)
        .wrapping_mul(if n < 4 { s.y_dc_scale } else { s.c_dc_scale })
        as i16;
    /* XXX: only MPEG-1 */
    let quant_matrix = &s.intra_matrix;
    for i in 1..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_neg();
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 3;
                level = level.wrapping_sub(1) | 1;
                level = level.wrapping_neg();
            } else {
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 3;
                level = level.wrapping_sub(1) | 1;
            }
            block[j] = level as i16;
        }
    }
}

/// `dct_unquantize_mpeg1_inter_c` (static in C; exposed for the oracle).
///
/// # Panics
///
/// Panics if `n` is outside `0..=11`, if `block_last_index[n]` is outside
/// `0..=63`, or if the intra scantable is not a permutation of `0..=63`.
pub fn dct_unquantize_mpeg1_inter_c(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    let n_coeffs = s.block_last_index[n as usize];

    let quant_matrix = &s.inter_matrix;
    for i in 0..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_neg();
                level = level
                    .wrapping_mul(2)
                    .wrapping_add(1)
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 4;
                level = level.wrapping_sub(1) | 1;
                level = level.wrapping_neg();
            } else {
                level = level
                    .wrapping_mul(2)
                    .wrapping_add(1)
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 4;
                level = level.wrapping_sub(1) | 1;
            }
            block[j] = level as i16;
        }
    }
}

/// `dct_unquantize_mpeg2_intra_c` (static in C; exposed for the oracle).
///
/// # Panics
///
/// Panics if `n` is outside `0..=11`, if `block_last_index[n]` is outside
/// `0..=63`, if `q_scale_type != 0` and `qscale` is outside `0..=31`, or if
/// the intra scantable is not a permutation of `0..=63`.
pub fn dct_unquantize_mpeg2_intra_c(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    let mut qscale = qscale;
    if s.q_scale_type != 0 {
        qscale = MPEG2_NON_LINEAR_QSCALE[qscale as usize] as i32;
    } else {
        qscale = qscale.wrapping_shl(1);
    }

    let n_coeffs = s.block_last_index[n as usize];

    block[0] = (block[0] as i32)
        .wrapping_mul(if n < 4 { s.y_dc_scale } else { s.c_dc_scale })
        as i16;
    let quant_matrix = &s.intra_matrix;
    for i in 1..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_neg();
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 4;
                level = level.wrapping_neg();
            } else {
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 4;
            }
            block[j] = level as i16;
        }
    }
}

/// `dct_unquantize_mpeg2_intra_bitexact` (static in C; exposed for the
/// oracle). Installs itself in [`MPVUnquantDSPContext::dct_unquantize_mpeg2_intra`]
/// when `ff_mpv_unquantize_init` is called with `bitexact != 0`.
///
/// # Panics
///
/// Same as [`dct_unquantize_mpeg2_intra_c`].
pub fn dct_unquantize_mpeg2_intra_bitexact(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    let mut qscale = qscale;
    let mut sum = -1i32;

    if s.q_scale_type != 0 {
        qscale = MPEG2_NON_LINEAR_QSCALE[qscale as usize] as i32;
    } else {
        qscale = qscale.wrapping_shl(1);
    }

    let n_coeffs = s.block_last_index[n as usize];

    block[0] = (block[0] as i32)
        .wrapping_mul(if n < 4 { s.y_dc_scale } else { s.c_dc_scale })
        as i16;
    sum = sum.wrapping_add(block[0] as i32);
    let quant_matrix = &s.intra_matrix;
    for i in 1..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_neg();
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 4;
                level = level.wrapping_neg();
            } else {
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 4;
            }
            block[j] = level as i16;
            sum = sum.wrapping_add(level);
        }
    }
    block[63] ^= (sum & 1) as i16;
}

/// `dct_unquantize_mpeg2_inter_c` (static in C; exposed for the oracle).
///
/// # Panics
///
/// Same as [`dct_unquantize_mpeg2_intra_c`].
pub fn dct_unquantize_mpeg2_inter_c(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    let mut qscale = qscale;
    let mut sum = -1i32;

    if s.q_scale_type != 0 {
        qscale = MPEG2_NON_LINEAR_QSCALE[qscale as usize] as i32;
    } else {
        qscale = qscale.wrapping_shl(1);
    }

    let n_coeffs = s.block_last_index[n as usize];

    let quant_matrix = &s.inter_matrix;
    for i in 0..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_neg();
                level = level
                    .wrapping_mul(2)
                    .wrapping_add(1)
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 5;
                level = level.wrapping_neg();
            } else {
                level = level
                    .wrapping_mul(2)
                    .wrapping_add(1)
                    .wrapping_mul(qscale)
                    .wrapping_mul(quant_matrix[j] as i32)
                    >> 5;
            }
            block[j] = level as i16;
            sum = sum.wrapping_add(level);
        }
    }
    block[63] ^= (sum & 1) as i16;
}

/// `dct_unquantize_h263_intra_c` (static in C; exposed for the oracle).
///
/// # Panics
///
/// Panics if `n` is outside `0..=11`, if `block_last_index[n]` is negative
/// while `h263_aic == 0` (or while `ac_pred == 0`), or if it is outside
/// `0..=63`.
pub fn dct_unquantize_h263_intra_c(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    debug_assert!(s.block_last_index[n as usize] >= 0 || s.h263_aic != 0);

    let qmul = qscale.wrapping_shl(1);

    let qadd;
    if s.h263_aic == 0 {
        block[0] = (block[0] as i32)
            .wrapping_mul(if n < 4 { s.y_dc_scale } else { s.c_dc_scale })
            as i16;
        qadd = qscale.wrapping_sub(1) | 1;
    } else {
        qadd = 0;
    }
    let n_coeffs = if s.ac_pred != 0 {
        63
    } else {
        s.intra_scantable.raster_end[s.block_last_index[n as usize] as usize] as i32
    };

    for i in 1..=n_coeffs {
        let mut level = block[i as usize] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_mul(qmul).wrapping_sub(qadd);
            } else {
                level = level.wrapping_mul(qmul).wrapping_add(qadd);
            }
            block[i as usize] = level as i16;
        }
    }
}

/// `dct_unquantize_h263_inter_c` (static in C; exposed for the oracle).
///
/// # Panics
///
/// Panics if `n` is outside `0..=11` or if `block_last_index[n]` is outside
/// `0..=63`.
pub fn dct_unquantize_h263_inter_c(
    s: &MpegEncContext,
    block: &mut [i16; 64],
    n: i32,
    qscale: i32,
) {
    debug_assert!(s.block_last_index[n as usize] >= 0);

    let qadd = qscale.wrapping_sub(1) | 1;
    let qmul = qscale.wrapping_shl(1);

    let n_coeffs = s.inter_scantable.raster_end[s.block_last_index[n as usize] as usize] as i32;

    for i in 0..=n_coeffs {
        let mut level = block[i as usize] as i32;
        if level != 0 {
            if level < 0 {
                level = level.wrapping_mul(qmul).wrapping_sub(qadd);
            } else {
                level = level.wrapping_mul(qmul).wrapping_add(qadd);
            }
            block[i as usize] = level as i16;
        }
    }
}

/// `ff_mpv_unquantize_init` (mpegvideo_unquantize.c).
///
/// Installs the six C reference dequantizers. `bitexact` selects
/// [`dct_unquantize_mpeg2_intra_bitexact`] for
/// [`MPVUnquantDSPContext::dct_unquantize_mpeg2_intra`]. `q_scale_type` is
/// only consumed by the MIPS architecture override (not ported) and is
/// ignored here, matching the non-MIPS C preprocessor macro that drops it.
pub fn ff_mpv_unquantize_init(
    s: &mut MPVUnquantDSPContext,
    bitexact: bool,
    q_scale_type: i32,
) {
    let _ = q_scale_type;

    s.dct_unquantize_h263_intra = dct_unquantize_h263_intra_c;
    s.dct_unquantize_h263_inter = dct_unquantize_h263_inter_c;
    s.dct_unquantize_mpeg1_intra = dct_unquantize_mpeg1_intra_c;
    s.dct_unquantize_mpeg1_inter = dct_unquantize_mpeg1_inter_c;
    s.dct_unquantize_mpeg2_intra = dct_unquantize_mpeg2_intra_c;
    if bitexact {
        s.dct_unquantize_mpeg2_intra = dct_unquantize_mpeg2_intra_bitexact;
    }
    s.dct_unquantize_mpeg2_inter = dct_unquantize_mpeg2_inter_c;
}
