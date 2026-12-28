//! Motion-estimation comparison functions — literal port of FFmpeg
//! release/9.1 `libavcodec/me_cmp.c` (+ `libavcodec/me_cmp.h`).
//!
//! # Status
//!
//! Every function of the C file is ported literally: the SSE / SAD /
//! median-SAD / NSSE / VSAD / VSSE / zero comparison family, the
//! `pix_abs[size][x2/y2/xy2]` half-/quarter-pel variants, the
//! Hadamard (SATD) diff/intra family, the DCT-based `dct_sad` /
//! `dct264_sad` / `dct_max` / `quant_psnr` / `rd` / `bit` family, the
//! `sum_abs_dctelem` helper, `ff_set_cmp` and `ff_me_cmp_init`.
//! Integer math is bit-exact; C wrapping/truncating casts are reproduced
//! with explicit `as` / `wrapping_*`.
//!
//! # Mapping onto the crate's model
//!
//! * C `MPVEncContext *` / `AVCodecContext *` become the crate's
//!   [`MPVEncContext`](crate::mpegvideo_enc::MPVEncContext) /
//!   [`Avctx`](crate::mpegvideo_enc::Avctx) mirrors; the pixel callbacks
//!   take `Option<&mut MPVEncContext>` (the C `me_cmp_func` first argument
//!   is `NULL` for the plain pixel comparators, mirrored as `None`).
//! * C raw pixel pointers + `ptrdiff_t stride` become `&[u8]` slices plus
//!   `stride: isize`; a row's byte offset is `y * stride` (the crate's
//!   convention — negative strides cannot be addressed by a safe slice).
//! * `ff_square_tab` is the crate's
//!   [`FF_SQUARE_TAB`](crate::mathtables::FF_SQUARE_TAB) (port of
//!   `libavcodec/mathtables.c`); `sq = ff_square_tab + 256` becomes the
//!   centred index `FF_SQUARE_TAB[(d + 256) as usize]`.
//! * `mid_pred` resolves to `median3_c` upstream (`mathops.h` maps the
//!   macro); it is ported literally from `median3_c`.
//! * `dct_sad` / `dct_max` / `quant_psnr` / `rd` / `bit` call the crate's
//!   DSP contexts (`pdsp.diff_pixels[_unaligned]`, `fdsp.fdct`,
//!   `idsp.idct_add`), `dct_quantize`, `dct_unquantize_{inter,intra}`,
//!   `ff_simple_idct_int16_8bit` and `sse_cmp[1]` exactly as the C does.
//! * `ff_me_cmp_init` mirrors the C `memset(c, 0, sizeof(*c))` with
//!   `MECmpContext::default()`.
//!
//! # Traps found while porting
//!
//! * `sse*_c` accumulates into `int` but adds a `uint32_t` table entry:
//!   the C addition is unsigned and wraps; reproduced with
//!   `wrapping_add` (the centred `FF_SQUARE_TAB` index is `d + 256`, not a
//!   negative slice index).
//! * `pix_median_abs16_c` / `pix_median_abs8_c` use the `V(x)` macro
//!   against *advanced* row pointers (`V(-stride)` = previous row); the
//!   port keeps a running absolute offset `o = i * stride` so
//!   `V(j - stride)` becomes `v(o + j - stride)` (always >= 0 for
//!   `i >= 1`).
//! * `nsse*_c` reads `c->c.avctx->nsse_weight` when `c != NULL` and
//!   defaults to weight **8** otherwise; `score2` is a *signed* sum of
//!   absolute-value differences and is `FFABS`-ed only at the end.
//! * `hadamard8_intra8x8_c` subtracts `FFABS(temp[0] + temp[32])` (the
//!   DC / "-mean" term) *after* the butterfly sum; `hadamard8_diff8x8_c`
//!   does not.
//! * `dct264_sad8x8_c`'s `DCT8_1D` runs twice: the row pass stores back
//!   into `int16_t dct[8][8]` (truncating), the column pass only
//!   accumulates `FFABS` of the (untruncated) `int` results.
//! * `quant_psnr8x8_c` forces `s->c.mb_intra = 0` and unquantizes with
//!   `dct_unquantize_inter` (not intra); `rd8x8_c` / `bit8x8_c` branch on
//!   the *current* `mb_intra` for both the VLC table set and the
//!   unquantizer.
//! * `rd8x8_c` / `bit8x8_c` index the AC length tables with
//!   `UNI_AC_ENC_INDEX(run, level) = run * 128 + level` where
//!   `level = coeff + 64`; the escape branch is taken when
//!   `(level & ~127) != 0`. The DC term uses `luma_dc_vlc_length[temp[0] + 256]`.
//! * `rd8x8_c`'s rate-distortion cost is
//!   `distortion + ((bits * qscale * qscale * 109 + 64) >> 7)` and the
//!   distortion is `sse_cmp[1](NULL, lsrc2, lsrc1, 8, 8)` (note the
//!   swapped arguments and the local 8x8 copies).
//! * `ff_set_cmp` masks `type &= 0xFF` (so `FF_CMP_CHROMA` (256) aliases
//!   the luma type), handles `FF_CMP_ZERO` (7) specially *before* the
//!   table bounds check, and rejects `type >= 16` / unavailable /
//!   mpv-only-without-mpvenc with `AVERROR(EINVAL)`.
//! * `ff_me_cmp_init` leaves `w53` / `w97` unset in the C unless
//!   `CONFIG_SNOW_*`; see "Documented limits".
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_me_cmp_init_{aarch64,arm,ppc,riscv,
//!   x86,mips}` SIMD overrides are not ported (SIMD kernels are outside
//!   this crate); `ff_me_cmp_init` installs the pure-C reference
//!   functions, which are bit-exact with the asm kernels for all valid
//!   inputs. The `avctx` argument is therefore unused.
//! * `w53` / `w97` (the Snow DWT comparators, `ff_dsputil_init_dwt`) are
//!   left `None`: `crate::snow_dwt` exposes a different callback signature
//!   (`fn(&[u8], &[u8], i32, i32)`, no context) and the DWT hook is out of
//!   scope for this module, exactly as in the sibling `mpegvideo_enc`
//!   port. A full build with `CONFIG_SNOW` would wire them here.
//! * C `av_log` / `av_assert2` are no-ops in a release build; the
//!   `ff_set_cmp` error log line is dropped (the return value is
//!   preserved) and `av_assert2(level - 64)` in `rd` / `bit` is compiled
//!   out.
//! * C takes `ptrdiff_t stride` and supports negative strides when the
//!   caller's pointer points into the middle of a larger buffer. A safe
//!   Rust slice cannot address memory before its start, so only
//!   non-negative row offsets are supported (a negative stride panics via
//!   the slice index), matching the crate's other DSP ports.
//! * C does not bounds-check the pixel buffers; Rust panics if a slice is
//!   shorter than the block the function reads (including the one extra
//!   column read by the `x2` / `xy2` variants and the extra row read by
//!   `y2` / `xy2`).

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
    clippy::module_name_repetitions,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::unused_self,
    clippy::bool_to_int_with_if,
    clippy::let_and_return,
    clippy::needless_late_init,
    clippy::clone_on_copy,
    clippy::borrow_as_ptr,
    clippy::unnecessary_cast
)]

use crate::mathtables::FF_SQUARE_TAB;
use crate::mpegvideo_enc::{Avctx, MECmpContext, MeCmpFunc, MPVEncContext};
use rustmpeg_codec_core::simple_idct::ff_simple_idct_int16_8bit;

/// `AVERROR(EINVAL)` (libavutil/error.h + <errno.h>).
pub const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// Constants (avcodec.h) — ff_set_cmp comparison-function selection.
// ---------------------------------------------------------------------------

pub const FF_CMP_SAD: i32 = 0;
pub const FF_CMP_SSE: i32 = 1;
pub const FF_CMP_SATD: i32 = 2;
pub const FF_CMP_DCT: i32 = 3;
pub const FF_CMP_PSNR: i32 = 4;
pub const FF_CMP_BIT: i32 = 5;
pub const FF_CMP_RD: i32 = 6;
pub const FF_CMP_ZERO: i32 = 7;
pub const FF_CMP_VSAD: i32 = 8;
pub const FF_CMP_VSSE: i32 = 9;
pub const FF_CMP_NSSE: i32 = 10;
pub const FF_CMP_W53: i32 = 11;
pub const FF_CMP_W97: i32 = 12;
pub const FF_CMP_DCTMAX: i32 = 13;
pub const FF_CMP_DCT264: i32 = 14;
pub const FF_CMP_MEDIAN_SAD: i32 = 15;
pub const FF_CMP_CHROMA: i32 = 256;

/// `UNI_AC_ENC_INDEX(run, level)` (mpegvideoenc.h).
#[inline]
fn uni_ac_enc_index(run: i32, level: i32) -> usize {
    (run * 128 + level) as usize
}

/// `sq[d]` where `sq = ff_square_tab + 256` (centred table).
#[inline]
fn sq_idx(d: i32) -> u32 {
    FF_SQUARE_TAB[(d + 256) as usize]
}

/// `avg2(a, b)` (me_cmp.c).
#[inline]
fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

/// `avg4(a, b, c, d)` (me_cmp.c).
#[inline]
fn avg4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    (a + b + c + d + 2) >> 2
}

/// `mid_pred` == `median3_c` (mathops.h; the `mid_pred` macro maps to
/// `median3_c`).  Ported literally from `median3_c`.
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// `copy_block8` (copy_block.h): 8 bytes per row, `h` rows.
#[inline]
fn copy_block8(dst: &mut [u8], src: &[u8], w: usize, stride: isize, h: i32) {
    for y in 0..h {
        let o = (y as isize * stride) as usize;
        dst[y as usize * w..y as usize * w + w].copy_from_slice(&src[o..o + w]);
    }
}

// ---------------------------------------------------------------------------
// SSE / SAD / median / NSSE / zero comparison family
// ---------------------------------------------------------------------------

pub fn sse4_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        s = s.wrapping_add(sq_idx(pix1[o] as i32 - pix2[o] as i32) as i32);
        s = s.wrapping_add(sq_idx(pix1[o + 1] as i32 - pix2[o + 1] as i32) as i32);
        s = s.wrapping_add(sq_idx(pix1[o + 2] as i32 - pix2[o + 2] as i32) as i32);
        s = s.wrapping_add(sq_idx(pix1[o + 3] as i32 - pix2[o + 3] as i32) as i32);
    }
    s
}

pub fn sse8_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        for j in 0..8 {
            s = s.wrapping_add(sq_idx(pix1[o + j] as i32 - pix2[o + j] as i32) as i32);
        }
    }
    s
}

pub fn sse16_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        for j in 0..16 {
            s = s.wrapping_add(sq_idx(pix1[o + j] as i32 - pix2[o + j] as i32) as i32);
        }
    }
    s
}

pub fn sum_abs_dctelem_c(block: &[i16; 64]) -> i32 {
    let mut sum = 0i32;
    for i in 0..64 {
        sum += (block[i] as i32).abs();
    }
    sum
}

pub fn pix_abs16_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        for j in 0..16 {
            s += (pix1[o + j] as i32 - pix2[o + j] as i32).abs();
        }
    }
    s
}

pub fn pix_median_abs16_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    let v = |x: isize| -> i32 { pix1[x as usize] as i32 - pix2[x as usize] as i32 };
    s += v(0).abs();
    for j in 1..16 {
        s += (v(j as isize) - v(j as isize - 1)).abs();
    }
    let mut o = stride;
    for _i in 1..h {
        s += (v(o) - v(o - stride)).abs();
        for j in 1..16 {
            let jj = j as isize;
            let a = v(o + jj - stride);
            let b = v(o + jj - 1);
            let c = v(o + jj - stride - 1);
            s += (v(o + jj) - mid_pred(a, b, a + b - c)).abs();
        }
        o += stride;
    }
    s
}

pub fn pix_abs16_x2_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        for j in 0..16 {
            s += (pix1[o + j] as i32 - avg2(pix2[o + j] as i32, pix2[o + j + 1] as i32)).abs();
        }
    }
    s
}

pub fn pix_abs16_y2_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        let o3 = o + stride as usize;
        for j in 0..16 {
            s += (pix1[o + j] as i32 - avg2(pix2[o + j] as i32, pix2[o3 + j] as i32)).abs();
        }
    }
    s
}

pub fn pix_abs16_xy2_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        let o3 = o + stride as usize;
        for j in 0..16 {
            s += (pix1[o + j] as i32
                - avg4(pix2[o + j] as i32, pix2[o + j + 1] as i32, pix2[o3 + j] as i32, pix2[o3 + j + 1] as i32))
                .abs();
        }
    }
    s
}

pub fn pix_abs8_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        for j in 0..8 {
            s += (pix1[o + j] as i32 - pix2[o + j] as i32).abs();
        }
    }
    s
}

pub fn pix_median_abs8_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    let v = |x: isize| -> i32 { pix1[x as usize] as i32 - pix2[x as usize] as i32 };
    s += v(0).abs();
    for j in 1..8 {
        s += (v(j as isize) - v(j as isize - 1)).abs();
    }
    let mut o = stride;
    for _i in 1..h {
        s += (v(o) - v(o - stride)).abs();
        for j in 1..8 {
            let jj = j as isize;
            let a = v(o + jj - stride);
            let b = v(o + jj - 1);
            let c = v(o + jj - stride - 1);
            s += (v(o + jj) - mid_pred(a, b, a + b - c)).abs();
        }
        o += stride;
    }
    s
}

pub fn pix_abs8_x2_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        for j in 0..8 {
            s += (pix1[o + j] as i32 - avg2(pix2[o + j] as i32, pix2[o + j + 1] as i32)).abs();
        }
    }
    s
}

pub fn pix_abs8_y2_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        let o3 = o + stride as usize;
        for j in 0..8 {
            s += (pix1[o + j] as i32 - avg2(pix2[o + j] as i32, pix2[o3 + j] as i32)).abs();
        }
    }
    s
}

pub fn pix_abs8_xy2_c(_unused: Option<&mut MPVEncContext>, pix1: &[u8], pix2: &[u8], stride: isize, h: i32) -> i32 {
    let mut s = 0i32;
    for i in 0..h {
        let o = (i as isize * stride) as usize;
        let o3 = o + stride as usize;
        for j in 0..8 {
            s += (pix1[o + j] as i32
                - avg4(pix2[o + j] as i32, pix2[o + j + 1] as i32, pix2[o3 + j] as i32, pix2[o3 + j + 1] as i32))
                .abs();
        }
    }
    s
}

pub fn nsse16_c(c: Option<&mut MPVEncContext>, s1: &[u8], s2: &[u8], stride: isize, h: i32) -> i32 {
    let mut score1 = 0i32;
    let mut score2 = 0i32;
    for y in 0..h {
        let o = (y as isize * stride) as usize;
        for x in 0..16 {
            let d = s1[o + x] as i32 - s2[o + x] as i32;
            score1 += d * d;
        }
        if y + 1 < h {
            for x in 0..15 {
                let a = (s1[o + x] as i32 - s1[o + x + stride as usize] as i32
                    - s1[o + x + 1] as i32 + s1[o + x + stride as usize + 1] as i32).abs();
                let b = (s2[o + x] as i32 - s2[o + x + stride as usize] as i32
                    - s2[o + x + 1] as i32 + s2[o + x + stride as usize + 1] as i32).abs();
                score2 += a - b;
            }
        }
    }
    let w = c.map_or(8, |c| c.c.avctx.nsse_weight);
    score1 + score2.abs() * w
}

pub fn nsse8_c(c: Option<&mut MPVEncContext>, s1: &[u8], s2: &[u8], stride: isize, h: i32) -> i32 {
    let mut score1 = 0i32;
    let mut score2 = 0i32;
    for y in 0..h {
        let o = (y as isize * stride) as usize;
        for x in 0..8 {
            let d = s1[o + x] as i32 - s2[o + x] as i32;
            score1 += d * d;
        }
        if y + 1 < h {
            for x in 0..7 {
                let a = (s1[o + x] as i32 - s1[o + x + stride as usize] as i32
                    - s1[o + x + 1] as i32 + s1[o + x + stride as usize + 1] as i32).abs();
                let b = (s2[o + x] as i32 - s2[o + x + stride as usize] as i32
                    - s2[o + x + 1] as i32 + s2[o + x + stride as usize + 1] as i32).abs();
                score2 += a - b;
            }
        }
    }
    let w = c.map_or(8, |c| c.c.avctx.nsse_weight);
    score1 + score2.abs() * w
}

pub fn zero_cmp(_s: Option<&mut MPVEncContext>, _a: &[u8], _b: &[u8], _stride: isize, _h: i32) -> i32 {
    0
}

// ---------------------------------------------------------------------------
// ff_set_cmp
// ---------------------------------------------------------------------------

/// `ff_set_cmp` (me_cmp.c).  The C uses a designated-initializer table
/// indexed by `FF_CMP_*` with `offsetof(MECmpContext, array)`; the port
/// selects the array explicitly.  Entry 7 (`FF_CMP_ZERO`) is unavailable
/// in the table (handled specially before the bounds check).
pub fn ff_set_cmp(c: &MECmpContext, cmp: &mut [Option<MeCmpFunc>; 6], typ: i32, mpvenc: bool) -> i32 {
    // (available, mpv_only) per FF_CMP_* index; 7 (ZERO) is unavailable.
    const CMP_FUNC_LIST: [(bool, bool); 16] = [
        (true, false), // SAD
        (true, false), // SSE
        (true, false), // SATD
        (true, true),  // DCT
        (true, true),  // PSNR
        (true, true),  // BIT
        (true, true),  // RD
        (false, false),// ZERO (handled before the table)
        (true, false), // VSAD
        (true, false), // VSSE
        (true, false), // NSSE
        (true, false), // W53
        (true, false), // W97
        (true, true),  // DCTMAX
        (true, true),  // DCT264
        (true, false), // MEDIAN_SAD
    ];
    let typ = typ & 0xFF;
    if typ == FF_CMP_ZERO {
        for i in 0..6 {
            cmp[i] = Some(zero_cmp);
        }
        return 0;
    }
    if typ < 0 || typ as usize >= CMP_FUNC_LIST.len() {
        return AVERROR_EINVAL;
    }
    let (available, mpv_only) = CMP_FUNC_LIST[typ as usize];
    if !available || (!mpvenc && mpv_only) {
        return AVERROR_EINVAL;
    }
    let arr: [&[Option<MeCmpFunc>; 6]; 15] = [
        &c.sad, &c.sse, &c.hadamard8_diff, &c.dct_sad, &c.quant_psnr, &c.bit, &c.rd,
        &c.vsad, &c.vsse, &c.nsse, &c.w53, &c.w97, &c.dct_max, &c.dct264_sad, &c.median_sad,
    ];
    // Map the FF_CMP_* index onto the table above (7 / ZERO is unreachable).
    let sel = match typ {
        FF_CMP_SAD => 0,
        FF_CMP_SSE => 1,
        FF_CMP_SATD => 2,
        FF_CMP_DCT => 3,
        FF_CMP_PSNR => 4,
        FF_CMP_BIT => 5,
        FF_CMP_RD => 6,
        FF_CMP_VSAD => 7,
        FF_CMP_VSSE => 8,
        FF_CMP_NSSE => 9,
        FF_CMP_W53 => 10,
        FF_CMP_W97 => 11,
        FF_CMP_DCTMAX => 12,
        FF_CMP_DCT264 => 13,
        _ => 14, // FF_CMP_MEDIAN_SAD
    };
    for i in 0..6 {
        cmp[i] = arr[sel][i];
    }
    0
}

// ---------------------------------------------------------------------------
// Hadamard (SATD) family
// ---------------------------------------------------------------------------

#[inline]
fn butterfly2(o1: &mut i32, o2: &mut i32, i1: i32, i2: i32) {
    *o1 = i1 + i2;
    *o2 = i1 - i2;
}

#[inline]
fn butterfly1(x: &mut i32, y: &mut i32) {
    let a = *x;
    let b = *y;
    *x = a + b;
    *y = a - b;
}

#[inline]
fn butterflya(x: i32, y: i32) -> i32 {
    (x + y).abs() + (x - y).abs()
}

/// Split a mutable borrow of two distinct elements of `t` (a != b).
#[inline]
fn mut2<'a>(t: &'a mut [i32], a: usize, b: usize) -> (&'a mut i32, &'a mut i32) {
    if a < b {
        let (x, y) = t.split_at_mut(b);
        (&mut x[a], &mut y[0])
    } else {
        let (x, y) = t.split_at_mut(a);
        (&mut y[0], &mut x[b])
    }
}

pub fn hadamard8_diff8x8_c(_unused: Option<&mut MPVEncContext>, dst: &[u8], src: &[u8], stride: isize, _h: i32) -> i32 {
    let mut temp = [0i32; 64];
    let mut sum = 0i32;
    for i in 0..8 {
        let o = (i as isize * stride) as usize;
        let d = |x: usize| -> i32 { src[o + x] as i32 - dst[o + x] as i32 };
        { let (p, q) = mut2(&mut temp, 8 * i, 8 * i + 1); butterfly2(p, q, d(0), d(1)); }
        { let (p, q) = mut2(&mut temp, 8 * i + 2, 8 * i + 3); butterfly2(p, q, d(2), d(3)); }
        { let (p, q) = mut2(&mut temp, 8 * i + 4, 8 * i + 5); butterfly2(p, q, d(4), d(5)); }
        { let (p, q) = mut2(&mut temp, 8 * i + 6, 8 * i + 7); butterfly2(p, q, d(6), d(7)); }

        { let (p, q) = mut2(&mut temp, 8 * i, 8 * i + 2); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 1, 8 * i + 3); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 4, 8 * i + 6); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 5, 8 * i + 7); butterfly1(p, q); }

        { let (p, q) = mut2(&mut temp, 8 * i, 8 * i + 4); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 1, 8 * i + 5); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 2, 8 * i + 6); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 3, 8 * i + 7); butterfly1(p, q); }
    }
    for i in 0..8 {
        { let (p, q) = mut2(&mut temp, i, 8 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 16 + i, 24 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 32 + i, 40 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 48 + i, 56 + i); butterfly1(p, q); }

        { let (p, q) = mut2(&mut temp, i, 16 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 + i, 24 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 32 + i, 48 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 40 + i, 56 + i); butterfly1(p, q); }

        sum += butterflya(temp[i], temp[32 + i])
            + butterflya(temp[8 + i], temp[40 + i])
            + butterflya(temp[16 + i], temp[48 + i])
            + butterflya(temp[24 + i], temp[56 + i]);
    }
    sum
}

pub fn hadamard8_intra8x8_c(_unused: Option<&mut MPVEncContext>, src: &[u8], _dummy: &[u8], stride: isize, _h: i32) -> i32 {
    let mut temp = [0i32; 64];
    let mut sum = 0i32;
    for i in 0..8 {
        let o = (i as isize * stride) as usize;
        let d = |x: usize| -> i32 { src[o + x] as i32 };
        { let (p, q) = mut2(&mut temp, 8 * i, 8 * i + 1); butterfly2(p, q, d(0), d(1)); }
        { let (p, q) = mut2(&mut temp, 8 * i + 2, 8 * i + 3); butterfly2(p, q, d(2), d(3)); }
        { let (p, q) = mut2(&mut temp, 8 * i + 4, 8 * i + 5); butterfly2(p, q, d(4), d(5)); }
        { let (p, q) = mut2(&mut temp, 8 * i + 6, 8 * i + 7); butterfly2(p, q, d(6), d(7)); }

        { let (p, q) = mut2(&mut temp, 8 * i, 8 * i + 2); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 1, 8 * i + 3); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 4, 8 * i + 6); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 5, 8 * i + 7); butterfly1(p, q); }

        { let (p, q) = mut2(&mut temp, 8 * i, 8 * i + 4); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 1, 8 * i + 5); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 2, 8 * i + 6); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 * i + 3, 8 * i + 7); butterfly1(p, q); }
    }
    for i in 0..8 {
        { let (p, q) = mut2(&mut temp, i, 8 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 16 + i, 24 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 32 + i, 40 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 48 + i, 56 + i); butterfly1(p, q); }

        { let (p, q) = mut2(&mut temp, i, 16 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 8 + i, 24 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 32 + i, 48 + i); butterfly1(p, q); }
        { let (p, q) = mut2(&mut temp, 40 + i, 56 + i); butterfly1(p, q); }

        sum += butterflya(temp[i], temp[32 + i])
            + butterflya(temp[8 + i], temp[40 + i])
            + butterflya(temp[16 + i], temp[48 + i])
            + butterflya(temp[24 + i], temp[56 + i]);
    }
    sum -= (temp[0] + temp[32]).abs(); // -mean
    sum
}

// ---------------------------------------------------------------------------
// DCT-based family
// ---------------------------------------------------------------------------

/// `DCT8_1D` (me_cmp.c): one 8-point DCT pass over `src`, returning the
/// untruncated `int` results (the caller decides whether to store back
/// into `int16_t` or accumulate `FFABS`).
#[inline]
fn dct8_1d(src: [i32; 8]) -> [i32; 8] {
    let s07 = src[0] + src[7];
    let s16 = src[1] + src[6];
    let s25 = src[2] + src[5];
    let s34 = src[3] + src[4];
    let a0 = s07 + s34;
    let a1 = s16 + s25;
    let a2 = s07 - s34;
    let a3 = s16 - s25;
    let d07 = src[0] - src[7];
    let d16 = src[1] - src[6];
    let d25 = src[2] - src[5];
    let d34 = src[3] - src[4];
    let a4 = d16 + d25 + (d07 + (d07 >> 1));
    let a5 = d07 - d34 - (d25 + (d25 >> 1));
    let a6 = d07 + d34 - (d16 + (d16 >> 1));
    let a7 = d16 - d25 + (d34 + (d34 >> 1));
    [
        a0 + a1,
        a4 + (a7 >> 2),
        a2 + (a3 >> 1),
        a5 + (a6 >> 2),
        a0 - a1,
        a6 - (a5 >> 2),
        (a2 >> 1) - a3,
        (a4 >> 2) - a7,
    ]
}

pub fn dct_sad8x8_c(s: Option<&mut MPVEncContext>, src1: &[u8], src2: &[u8], stride: isize, _h: i32) -> i32 {
    let s = s.unwrap();
    let mut temp = [0i16; 64];
    (s.pdsp.diff_pixels_unaligned)(&mut temp, src1, src2, stride);
    (s.fdsp.fdct)(&mut temp);
    s.sum_abs_dctelem.unwrap()(&temp)
}

pub fn dct264_sad8x8_c(s: Option<&mut MPVEncContext>, src1: &[u8], src2: &[u8], stride: isize, _h: i32) -> i32 {
    let s = s.unwrap();
    // C declares `int16_t dct[8][8]` and passes `dct[0]` to diff_pixels,
    // which relies on the 8 rows being contiguous (64 int16_t).  A flat
    // [i16; 64] reproduces that layout; `dct[i][x]` becomes `dct[i*8+x]`.
    let mut dct = [0i16; 64];
    let mut sum = 0i32;
    (s.pdsp.diff_pixels_unaligned)(&mut dct, src1, src2, stride);
    // Row pass: SRC(x) = dct[i][x], DST(x, v) = dct[i][x] = v (truncating).
    for i in 0..8 {
        let b = i * 8;
        let src = [
            dct[b] as i32, dct[b + 1] as i32, dct[b + 2] as i32, dct[b + 3] as i32,
            dct[b + 4] as i32, dct[b + 5] as i32, dct[b + 6] as i32, dct[b + 7] as i32,
        ];
        let out = dct8_1d(src);
        for x in 0..8 {
            dct[b + x] = out[x] as i16;
        }
    }
    // Column pass: SRC(x) = dct[x][i], DST(x, v) = sum += FFABS(v).
    for i in 0..8 {
        let src = [
            dct[i] as i32, dct[8 + i] as i32, dct[16 + i] as i32, dct[24 + i] as i32,
            dct[32 + i] as i32, dct[40 + i] as i32, dct[48 + i] as i32, dct[56 + i] as i32,
        ];
        let out = dct8_1d(src);
        for x in 0..8 {
            sum += out[x].abs();
        }
    }
    sum
}

pub fn dct_max8x8_c(s: Option<&mut MPVEncContext>, src1: &[u8], src2: &[u8], stride: isize, _h: i32) -> i32 {
    let s = s.unwrap();
    let mut temp = [0i16; 64];
    (s.pdsp.diff_pixels_unaligned)(&mut temp, src1, src2, stride);
    (s.fdsp.fdct)(&mut temp);
    let mut sum = 0i32;
    for i in 0..64 {
        sum = sum.max((temp[i] as i32).abs());
    }
    sum
}

pub fn quant_psnr8x8_c(s: Option<&mut MPVEncContext>, src1: &[u8], src2: &[u8], stride: isize, _h: i32) -> i32 {
    let s = s.unwrap();
    let mut temp = [0i16; 64];
    let mut bak = [0i16; 64];
    s.c.mb_intra = 0;
    (s.pdsp.diff_pixels_unaligned)(&mut temp, src1, src2, stride);
    bak.copy_from_slice(&temp);
    let mut i = 0i32;
    let qscale = s.c.qscale;
    s.c.block_last_index[0] = (s.dct_quantize)(s, &mut temp, 0, qscale, &mut i);
    (s.c.dct_unquantize_inter)(&s.c, &mut temp, 0, qscale);
    ff_simple_idct_int16_8bit(&mut temp);
    let mut sum = 0i32;
    for i in 0..64 {
        let d = temp[i] as i32 - bak[i] as i32;
        sum += d * d;
    }
    sum
}

pub fn rd8x8_c(s: Option<&mut MPVEncContext>, src1: &[u8], src2: &[u8], stride: isize, _h: i32) -> i32 {
    let s = s.unwrap();
    let mut temp = [0i16; 64];
    let mut lsrc1 = [0u8; 64];
    let mut lsrc2 = [0u8; 64];
    copy_block8(&mut lsrc1, src1, 8, stride, 8);
    copy_block8(&mut lsrc2, src2, 8, stride, 8);
    (s.pdsp.diff_pixels)(&mut temp, &lsrc1, &lsrc2, 8);
    let mut i = 0i32;
    let qscale = s.c.qscale;
    let last = (s.dct_quantize)(s, &mut temp, 0, qscale, &mut i);
    s.c.block_last_index[0] = last;
    let mut bits = 0i32;
    let (start_i, length, last_length);
    if s.c.mb_intra != 0 {
        start_i = 1;
        length = &s.intra_ac_vlc_length;
        last_length = &s.intra_ac_vlc_last_length;
        bits += s.luma_dc_vlc_length[(temp[0] + 256) as usize] as i32;
    } else {
        start_i = 0;
        length = &s.inter_ac_vlc_length;
        last_length = &s.inter_ac_vlc_last_length;
    }
    if last >= start_i {
        let mut run = 0i32;
        for i in start_i..last {
            let j = s.c.intra_scantable.permutated[i as usize] as usize;
            let mut level = temp[j] as i32;
            if level != 0 {
                level += 64;
                if level & !127 == 0 {
                    bits += length[uni_ac_enc_index(run, level)] as i32;
                } else {
                    bits += s.ac_esc_length;
                }
                run = 0;
            } else {
                run += 1;
            }
        }
        let i = s.c.intra_scantable.permutated[last as usize] as usize;
        let level = temp[i] as i32 + 64;
        if level & !127 == 0 {
            bits += last_length[uni_ac_enc_index(run, level)] as i32;
        } else {
            bits += s.ac_esc_length;
        }
    }
    if last >= 0 {
        if s.c.mb_intra != 0 {
            (s.c.dct_unquantize_intra)(&s.c, &mut temp, 0, qscale);
        } else {
            (s.c.dct_unquantize_inter)(&s.c, &mut temp, 0, qscale);
        }
    }
    (s.c.idsp.idct_add)(&mut lsrc2, 8, &mut temp);
    let distortion = s.sse_cmp[1].unwrap()(None, &lsrc2, &lsrc1, 8, 8);
    distortion + ((bits * qscale * qscale * 109 + 64) >> 7)
}

pub fn bit8x8_c(s: Option<&mut MPVEncContext>, src1: &[u8], src2: &[u8], stride: isize, _h: i32) -> i32 {
    let s = s.unwrap();
    let mut temp = [0i16; 64];
    (s.pdsp.diff_pixels_unaligned)(&mut temp, src1, src2, stride);
    let mut i = 0i32;
    let qscale = s.c.qscale;
    let last = (s.dct_quantize)(s, &mut temp, 0, qscale, &mut i);
    s.c.block_last_index[0] = last;
    let mut bits = 0i32;
    let (start_i, length, last_length);
    if s.c.mb_intra != 0 {
        start_i = 1;
        length = &s.intra_ac_vlc_length;
        last_length = &s.intra_ac_vlc_last_length;
        bits += s.luma_dc_vlc_length[(temp[0] + 256) as usize] as i32;
    } else {
        start_i = 0;
        length = &s.inter_ac_vlc_length;
        last_length = &s.inter_ac_vlc_last_length;
    }
    if last >= start_i {
        let mut run = 0i32;
        for i in start_i..last {
            let j = s.c.intra_scantable.permutated[i as usize] as usize;
            let mut level = temp[j] as i32;
            if level != 0 {
                level += 64;
                if level & !127 == 0 {
                    bits += length[uni_ac_enc_index(run, level)] as i32;
                } else {
                    bits += s.ac_esc_length;
                }
                run = 0;
            } else {
                run += 1;
            }
        }
        let i = s.c.intra_scantable.permutated[last as usize] as usize;
        let level = temp[i] as i32 + 64;
        if level & !127 == 0 {
            bits += last_length[uni_ac_enc_index(run, level)] as i32;
        } else {
            bits += s.ac_esc_length;
        }
    }
    bits
}

// ---------------------------------------------------------------------------
// VSAD / VSSE family (VSAD_INTRA / VSAD / VSSE_INTRA / VSSE macros)
// ---------------------------------------------------------------------------

macro_rules! vsad_intra {
    ($name:ident, $size:expr) => {
        pub fn $name(_unused: Option<&mut MPVEncContext>, s: &[u8], _dummy: &[u8], stride: isize, h: i32) -> i32 {
            let mut score = 0i32;
            for y in 1..h {
                let o = (y as isize * stride) as usize;
                let om = o - stride as usize;
                for x in (0..$size).step_by(4) {
                    score += (s[om + x] as i32 - s[o + x] as i32).abs();
                    score += (s[om + x + 1] as i32 - s[o + x + 1] as i32).abs();
                    score += (s[om + x + 2] as i32 - s[o + x + 2] as i32).abs();
                    score += (s[om + x + 3] as i32 - s[o + x + 3] as i32).abs();
                }
            }
            score
        }
    };
}
vsad_intra!(vsad_intra8_c, 8);
vsad_intra!(vsad_intra16_c, 16);

macro_rules! vsad {
    ($name:ident, $size:expr) => {
        pub fn $name(_unused: Option<&mut MPVEncContext>, s1: &[u8], s2: &[u8], stride: isize, h: i32) -> i32 {
            let mut score = 0i32;
            for y in 1..h {
                let o = (y as isize * stride) as usize;
                let om = o - stride as usize;
                for x in 0..$size {
                    score += (s1[om + x] as i32 - s2[om + x] as i32 - s1[o + x] as i32 + s2[o + x] as i32).abs();
                }
            }
            score
        }
    };
}
vsad!(vsad8_c, 8);
vsad!(vsad16_c, 16);

macro_rules! vsse_intra {
    ($name:ident, $size:expr) => {
        pub fn $name(_unused: Option<&mut MPVEncContext>, s: &[u8], _dummy: &[u8], stride: isize, h: i32) -> i32 {
            let mut score = 0i32;
            for y in 1..h {
                let o = (y as isize * stride) as usize;
                let om = o - stride as usize;
                for x in (0..$size).step_by(4) {
                    let a = s[om + x] as i32 - s[o + x] as i32;
                    let b = s[om + x + 1] as i32 - s[o + x + 1] as i32;
                    let c = s[om + x + 2] as i32 - s[o + x + 2] as i32;
                    let d = s[om + x + 3] as i32 - s[o + x + 3] as i32;
                    score += a * a + b * b + c * c + d * d;
                }
            }
            score
        }
    };
}
vsse_intra!(vsse_intra8_c, 8);
vsse_intra!(vsse_intra16_c, 16);

macro_rules! vsse {
    ($name:ident, $size:expr) => {
        pub fn $name(_unused: Option<&mut MPVEncContext>, s1: &[u8], s2: &[u8], stride: isize, h: i32) -> i32 {
            let mut score = 0i32;
            for y in 1..h {
                let o = (y as isize * stride) as usize;
                let om = o - stride as usize;
                for x in 0..$size {
                    let d = s1[om + x] as i32 - s2[om + x] as i32 - s1[o + x] as i32 + s2[o + x] as i32;
                    score += d * d;
                }
            }
            score
        }
    };
}
vsse!(vsse8_c, 8);
vsse!(vsse16_c, 16);

// ---------------------------------------------------------------------------
// WRAPPER8_16_SQ: 8x8 -> 16x16 wrappers
// ---------------------------------------------------------------------------

macro_rules! wrapper8_16 {
    ($name8:ident, $name16:ident) => {
        pub fn $name16(mut s: Option<&mut MPVEncContext>, dst: &[u8], src: &[u8], stride: isize, h: i32) -> i32 {
            let mut score = 0i32;
            score += $name8(s.as_mut().map(|x| &mut **x), dst, src, stride, 8);
            score += $name8(s.as_mut().map(|x| &mut **x), &dst[8..], &src[8..], stride, 8);
            if h == 16 {
                let o = 8 * stride as usize;
                score += $name8(s.as_mut().map(|x| &mut **x), &dst[o..], &src[o..], stride, 8);
                score += $name8(s.as_mut().map(|x| &mut **x), &dst[o + 8..], &src[o + 8..], stride, 8);
            }
            score
        }
    };
}

wrapper8_16!(hadamard8_diff8x8_c, hadamard8_diff16_c);
wrapper8_16!(hadamard8_intra8x8_c, hadamard8_intra16_c);
wrapper8_16!(dct_sad8x8_c, dct_sad16_c);
wrapper8_16!(dct264_sad8x8_c, dct264_sad16_c);
wrapper8_16!(dct_max8x8_c, dct_max16_c);
wrapper8_16!(quant_psnr8x8_c, quant_psnr16_c);
wrapper8_16!(rd8x8_c, rd16_c);
wrapper8_16!(bit8x8_c, bit16_c);

// ---------------------------------------------------------------------------
// ff_me_cmp_init
// ---------------------------------------------------------------------------

/// `ff_me_cmp_init` (me_cmp.c).  Installs the pure-C reference functions
/// (the C `memset(c, 0, sizeof(*c))` becomes `MECmpContext::default()`).
/// The `avctx` argument only feeds the architecture-specific SIMD dispatch
/// upstream, which is not ported; `w53` / `w97` stay `None` (see the
/// module-level "Documented limits").
pub fn ff_me_cmp_init(c: &mut MECmpContext, _avctx: &Avctx) {
    *c = MECmpContext::default();

    c.sum_abs_dctelem = Some(sum_abs_dctelem_c);

    /* TODO [0] 16  [1] 8 */
    c.pix_abs[0][0] = Some(pix_abs16_c);
    c.pix_abs[0][1] = Some(pix_abs16_x2_c);
    c.pix_abs[0][2] = Some(pix_abs16_y2_c);
    c.pix_abs[0][3] = Some(pix_abs16_xy2_c);
    c.pix_abs[1][0] = Some(pix_abs8_c);
    c.pix_abs[1][1] = Some(pix_abs8_x2_c);
    c.pix_abs[1][2] = Some(pix_abs8_y2_c);
    c.pix_abs[1][3] = Some(pix_abs8_xy2_c);

    c.hadamard8_diff[0] = Some(hadamard8_diff16_c);
    c.hadamard8_diff[1] = Some(hadamard8_diff8x8_c);
    c.hadamard8_diff[4] = Some(hadamard8_intra16_c);
    c.hadamard8_diff[5] = Some(hadamard8_intra8x8_c);
    c.dct_sad[0] = Some(dct_sad16_c);
    c.dct_sad[1] = Some(dct_sad8x8_c);
    c.dct_max[0] = Some(dct_max16_c);
    c.dct_max[1] = Some(dct_max8x8_c);
    c.dct264_sad[0] = Some(dct264_sad16_c);
    c.dct264_sad[1] = Some(dct264_sad8x8_c);
    c.sad[0] = Some(pix_abs16_c);
    c.sad[1] = Some(pix_abs8_c);
    c.sse[0] = Some(sse16_c);
    c.sse[1] = Some(sse8_c);
    c.sse[2] = Some(sse4_c);
    c.quant_psnr[0] = Some(quant_psnr16_c);
    c.quant_psnr[1] = Some(quant_psnr8x8_c);
    c.rd[0] = Some(rd16_c);
    c.rd[1] = Some(rd8x8_c);
    c.bit[0] = Some(bit16_c);
    c.bit[1] = Some(bit8x8_c);
    c.vsad[0] = Some(vsad16_c);
    c.vsad[1] = Some(vsad8_c);
    c.vsad[4] = Some(vsad_intra16_c);
    c.vsad[5] = Some(vsad_intra8_c);
    c.vsse[0] = Some(vsse16_c);
    c.vsse[1] = Some(vsse8_c);
    c.vsse[4] = Some(vsse_intra16_c);
    c.vsse[5] = Some(vsse_intra8_c);
    c.nsse[0] = Some(nsse16_c);
    c.nsse[1] = Some(nsse8_c);

    c.median_sad[0] = Some(pix_median_abs16_c);
    c.median_sad[1] = Some(pix_median_abs8_c);
}

// ---------------------------------------------------------------------------
// Unit tests (hand-computable; the full differential oracle lives in
// tests/oracle_video_me_cmp.rs).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpegvideo_enc::MECmpContext;

    fn ramp(n: usize, mul: i32, add: i32) -> Vec<u8> {
        (0..n).map(|i| (i as i32 * mul + add) as u8).collect()
    }

    #[test]
    fn avg_and_mid_pred() {
        // avg2(a,b) = (a+b+1)>>1 ; avg4 = (a+b+c+d+2)>>2
        for &(a, b) in &[(0, 0), (0, 1), (1, 1), (255, 255), (3, 4), (100, 200)] {
            assert_eq!(avg2(a, b), (a + b + 1) >> 1);
            assert_eq!(avg4(a, b, a, b), (a + b + a + b + 2) >> 2);
        }
        // mid_pred == median3_c
        for a in -3..=3 {
            for b in -3..=3 {
                for c in -3..=3 {
                    let mut v = [a, b, c];
                    v.sort();
                    assert_eq!(mid_pred(a, b, c), v[1], "mid_pred({a},{b},{c})");
                }
            }
        }
    }

    #[test]
    fn sse_hand() {
        // 4x1: diffs 1,-2,3,-4 -> 1+4+9+16 = 30
        let p1 = [10u8, 10, 10, 10];
        let p2 = [9u8, 12, 7, 14];
        assert_eq!(sse4_c(None, &p1, &p2, 4, 1), 30);
        // identical -> 0
        assert_eq!(sse4_c(None, &p1, &p1, 4, 1), 0);
        // 16-wide single row of the pat-0 ramp, stride 16
        let a = ramp(16, 37, 11);
        let b = ramp(16, 53, 7);
        let want: i32 = a.iter().zip(&b).map(|(&x, &y)| { let d = x as i32 - y as i32; d * d }).sum();
        assert_eq!(sse16_c(None, &a, &b, 16, 1), want);
        // 8-wide, two rows (stride 8)
        let a = ramp(16, 37, 11);
        let b = ramp(16, 53, 7);
        let want: i32 = a.iter().zip(&b).map(|(&x, &y)| { let d = x as i32 - y as i32; d * d }).sum();
        assert_eq!(sse8_c(None, &a, &b, 8, 2), want);
    }

    #[test]
    fn sad_hand() {
        let p1 = [10u8; 16];
        let mut p2 = [10u8; 16];
        p2[0] = 9;
        p2[1] = 12;
        p2[2] = 7;
        p2[3] = 14;
        assert_eq!(pix_abs16_c(None, &p1, &p2, 16, 1), 1 + 2 + 3 + 4);
        // x2: avg2(p2[j], p2[j+1])
        let p1 = [10u8; 16];
        let p2 = [0u8; 17];
        // avg2(0,0)=0 -> |10-0|*16 = 160
        assert_eq!(pix_abs16_x2_c(None, &p1, &p2, 16, 1), 160);
        // y2: avg2(pix2, pix2+stride); xy2 reuses this buffer and reads one
        // extra byte (pix2[stride + 16]), so it needs len 33.
        let p1 = [10u8; 16];
        let p2 = [0u8; 33];
        assert_eq!(pix_abs16_y2_c(None, &p1, &p2, 16, 1), 160);
        // xy2: avg4(0,0,0,0)=0
        assert_eq!(pix_abs16_xy2_c(None, &p1, &p2, 16, 1), 160);
    }

    #[test]
    fn sum_abs_dctelem_hand() {
        let mut blk = [0i16; 64];
        blk[0] = i16::MIN;
        blk[1] = i16::MAX;
        blk[2] = -1;
        assert_eq!(sum_abs_dctelem_c(&blk), 32768 + 32767 + 1);
    }

    #[test]
    fn hadamard_hand() {
        // identical blocks -> zero difference
        let p = ramp(64, 37, 11);
        assert_eq!(hadamard8_diff8x8_c(None, &p, &p, 8, 8), 0);
        // intra: constant block -> only the DC term survives; the -mean
        // subtraction makes a flat block score 0.
        let flat = [100u8; 64];
        assert_eq!(hadamard8_intra8x8_c(None, &flat, &flat, 8, 8), 0);
    }

    #[test]
    fn vsad_vsse_hand() {
        // two rows; vertical diff constant
        let s1 = [10u8, 10, 10, 10, 10, 10, 10, 10, 20, 20, 20, 20, 20, 20, 20, 20];
        let s2 = [0u8; 16];
        // vsad8: rows 0->1 diff 10 each col -> 8*10 = 80
        assert_eq!(vsad8_c(None, &s1, &s2, 8, 2), 80);
        // vsse8: 8*100 = 800
        assert_eq!(vsse8_c(None, &s1, &s2, 8, 2), 800);
        // intra uses only s (vertical diff of s itself): 10 per col -> 80
        assert_eq!(vsad_intra8_c(None, &s1, &s2, 8, 2), 80);
        assert_eq!(vsse_intra8_c(None, &s1, &s2, 8, 2), 800);
    }

    #[test]
    fn nsse_hand() {
        // 16x2 identical -> 0 regardless of weight
        let p = ramp(32, 37, 11);
        let mut avctx = Avctx::default();
        avctx.nsse_weight = 5;
        let mut ctx = MPVEncContext::default();
        ctx.c.avctx = avctx;
        assert_eq!(nsse16_c(Some(&mut ctx), &p, &p, 16, 2), 0);
        assert_eq!(nsse16_c(None, &p, &p, 16, 2), 0);
        // NULL context uses weight 8: score1 = 32*1 = 32 (diff 1 per pixel,
        // 16x2), score2 = 0 (no vertical structure) -> 32 + 0*8 = 32
        let p1 = [1u8; 32];
        let p2 = [0u8; 32];
        assert_eq!(nsse16_c(None, &p1, &p2, 16, 2), 32);
    }

    #[test]
    fn set_cmp_hand() {
        let mecc = MECmpContext::default();
        let mut cmp: [Option<MeCmpFunc>; 6] = [None; 6];
        // ZERO installs zero_cmp everywhere
        assert_eq!(ff_set_cmp(&mecc, &mut cmp, FF_CMP_ZERO, false), 0);
        for i in 0..6 {
            assert_eq!(cmp[i].unwrap()(None, &[], &[], 0, 0), 0);
        }
        // chroma alias
        let mut c2 = [None; 6];
        let mut c3 = [None; 6];
        assert_eq!(ff_set_cmp(&mecc, &mut c2, FF_CMP_CHROMA, false), ff_set_cmp(&mecc, &mut c3, FF_CMP_SAD, false));
        // mpv-only rejected without mpvenc, accepted with
        let mut c4 = [None; 6];
        assert_eq!(ff_set_cmp(&mecc, &mut c4, FF_CMP_DCT, false), AVERROR_EINVAL);
        assert_eq!(ff_set_cmp(&mecc, &mut c4, FF_CMP_DCT, true), 0);
        // out of range
        assert_eq!(ff_set_cmp(&mecc, &mut c4, 16, true), AVERROR_EINVAL);
        assert_eq!(ff_set_cmp(&mecc, &mut c4, -1, true), AVERROR_EINVAL);
    }

    #[test]
    fn me_cmp_init_wiring() {
        // fn item -> fn pointer coercion helper
        fn fp(f: MeCmpFunc) -> Option<MeCmpFunc> {
            Some(f)
        }
        let mut c = MECmpContext::default();
        // poison: ff_me_cmp_init must clear everything
        c.sad = [Some(zero_cmp); 6];
        c.w53 = [Some(zero_cmp); 6];
        ff_me_cmp_init(&mut c, &Avctx::default());
        assert_eq!(c.sad[0], fp(pix_abs16_c));
        assert_eq!(c.sad[1], fp(pix_abs8_c));
        assert_eq!(c.sse[0], fp(sse16_c));
        assert_eq!(c.sse[1], fp(sse8_c));
        assert_eq!(c.sse[2], fp(sse4_c));
        assert_eq!(c.pix_abs[0][0], fp(pix_abs16_c));
        assert_eq!(c.pix_abs[1][0], fp(pix_abs8_c));
        assert_eq!(c.median_sad[0], fp(pix_median_abs16_c));
        assert_eq!(c.median_sad[1], fp(pix_median_abs8_c));
        assert_eq!(c.vsad[0], fp(vsad16_c));
        assert_eq!(c.vsad[4], fp(vsad_intra16_c));
        assert_eq!(c.vsse[1], fp(vsse8_c));
        assert_eq!(c.nsse[0], fp(nsse16_c));
        assert_eq!(c.hadamard8_diff[0], fp(hadamard8_diff16_c));
        assert_eq!(c.hadamard8_diff[1], fp(hadamard8_diff8x8_c));
        assert_eq!(c.hadamard8_diff[4], fp(hadamard8_intra16_c));
        assert_eq!(c.hadamard8_diff[5], fp(hadamard8_intra8x8_c));
        assert_eq!(c.dct_sad[0], fp(dct_sad16_c));
        assert_eq!(c.dct_sad[1], fp(dct_sad8x8_c));
        assert_eq!(c.dct_max[0], fp(dct_max16_c));
        assert_eq!(c.dct264_sad[0], fp(dct264_sad16_c));
        assert_eq!(c.quant_psnr[0], fp(quant_psnr16_c));
        assert_eq!(c.rd[0], fp(rd16_c));
        assert_eq!(c.bit[0], fp(bit16_c));
        // w53/w97 stay None (documented deviation)
        assert!(c.w53.iter().all(Option::is_none));
        assert!(c.w97.iter().all(Option::is_none));
        assert!(c.sum_abs_dctelem.is_some());
        // unset slots stay None
        assert!(c.sad[2..].iter().all(Option::is_none));
        assert!(c.dct_sad[2..].iter().all(Option::is_none));
    }

    #[test]
    fn dct_sad_hand() {
        // default MPVEncContext has pdsp/fdsp C kernels; wire sum_abs_dctelem
        let mut ctx = MPVEncContext::default();
        ctx.sum_abs_dctelem = Some(sum_abs_dctelem_c);
        let p = ramp(64, 37, 11);
        // identical blocks -> zero difference -> DCT of zero -> 0
        assert_eq!(dct_sad8x8_c(Some(&mut ctx), &p, &p, 8, 8), 0);
        assert_eq!(dct_max8x8_c(Some(&mut ctx), &p, &p, 8, 8), 0);
        assert_eq!(dct264_sad8x8_c(Some(&mut ctx), &p, &p, 8, 8), 0);
        // a non-zero block gives a positive result
        let q = ramp(64, 53, 7);
        assert!(dct_sad8x8_c(Some(&mut ctx), &p, &q, 8, 8) > 0);
        assert!(dct_max8x8_c(Some(&mut ctx), &p, &q, 8, 8) > 0);
    }
}
