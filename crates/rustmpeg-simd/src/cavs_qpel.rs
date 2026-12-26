//! CAVS (AVS1-P2 JiZhun profile) quarter-pixel motion compensation.
//!
//! Ported from `libavcodec/x86/cavs_qpel.asm` (FFmpeg release/9.1) and the
//! C reference `libavcodec/cavsdsp.c` (`CAVS_SUBPIX`, `CAVS_SUBPIX_HV`,
//! `CAVS_MC`, `CAVS_MC` instantiations and `ff_cavsdsp_init`).  Note: the
//! task brief mentions `libavcodec/cavspredict.c`; that file does not exist
//! in release/9.1 — the CAVS qpel C reference lives in `libavcodec/cavsdsp.c`
//! (the intra predictors and loop filter are in `libavcodec/cavs.c`).
//!
//! # What upstream accelerates
//!
//! The x86 asm is SSE2-only and covers just four of the sixteen qpel
//! function-table entries (`luma_xy = (mx & 3) + 4 * (my & 3)`):
//!
//! | idx | C reference                    | asm kernel                                            |
//! |-----|--------------------------------|-------------------------------------------------------|
//! | 2   | `put/avg_cavs_qpel*_mc20_c`    | `ff_{put,avg}_cavs_qpel8_{h,mc20}_sse2`  (horizontal hpel) |
//! | 8   | `put/avg_cavs_qpel*_mc02_c`    | `ff_{put,avg}_cavs_qpel8_{v2,mc02}_sse2` (vertical hpel)   |
//! | 12  | `put/avg_cavs_qpel*_mc03_c`    | `ff_{put,avg}_cavs_qpel8_{v3,mc03}_sse2` (vertical qpel_r) |
//! | 4   | `put/avg_cavs_qpel*_mc01_c`    | `..._mc03_sse2(dst + 7*s, src + 8*s, -s)` (vertical qpel_l) |
//!
//! plus the 16-wide wrappers (two 8-wide calls, `QPEL_CAVS_XMM`) and
//! `mc00` (full-pel).  The remaining twelve modes (the `hv` 2-D filters
//! and the horizontal `qpel_l`/`qpel_r`) have **no** x86 SIMD
//! instantiation upstream and are scalar here; `mc00` is scalar copy /
//! `pavgb` here (upstream's full-pel SSE2 copy lives in `fpel.asm`, not
//! `cavs_qpel.asm`, and is a trivial memcpy).
//!
//! This module additionally provides **AVX2 16-wide** kernels (2x the SSE2
//! width) for the three filter families.  Upstream has no AVX2 CAVS qpel;
//! the AVX2 kernels are an extension of this port and are bit-exact with
//! the C reference (verified exhaustively).
//!
//! # Bit-exactness notes / traps
//!
//! * **`int16_t` temp truncation (`CAVS_SUBPIX_HV`).**  The C 2-D filters
//!   store the raw (unshifted) horizontal sums into
//!   `int16_t temp[8*(8+5)]`.  For the `qpel_l`/`qpel_r` horizontal
//!   coefficient sets the raw sum reaches `96*255 + 42*255 = 35190 >
//!   i16::MAX`, so the C assignment wraps (gcc two's-complement
//!   truncation).  The scalar HV path below reproduces this with
//!   `b as i16`; a "correct" 32-bit temp would differ from upstream C.
//!   The asm implements no HV mode, so only the scalar path sees this.
//! * **Saturating vertical qpel_r (`FILT_V3`).**  `42*r0 + 96*r1` fits
//!   `u16` (<= 35190) and `7*rm1 + 2*r2 + r3` fits `u16` (<= 2550), but
//!   their difference does not fit a signed or unsigned word.  The asm
//!   therefore uses `psubusw` (unsigned saturating subtract), `paddw 64`,
//!   `psrlw 7` (logical) and `packuswb`.  This is exactly equivalent to
//!   the C `cm[(b + 64) >> 7]` (arithmetic shift + clip) for every input:
//!   when `b >= 0` both give `min((b+64)>>7, 255)`; when `b < 0` the
//!   saturating subtraction yields 0 and `(0+64)>>7 == 0`, while the C
//!   `(b+64)>>7 <= 0` clips to 0.  The Rust kernels keep the asm's
//!   saturating form.
//! * **`SWAP` is a name permutation, not an instruction.**  `x86inc.asm`'s
//!   `SWAP 0,1,2,3,4` rotates register names left at assembly time.  The
//!   `CAVS_QPEL_MC03` 4-row unroll ends with `SWAP 0,1,2,3,4` + four
//!   `mova` fixups; given the rotation semantics those fixups are a
//!   semantic no-op (they restore the same `(row3,row4,row5,row6)` window
//!   and `m4` is always reloaded).  The Rust kernels therefore implement
//!   the equivalent **1-row sliding window**, which is bit-identical and
//!   additionally handles `h` values that are not multiples of 4 (the asm
//!   requires `h % 4 == 0` for `v2`/`v3`; upstream only ever passes 8 or
//!   16).
//! * **`mc01` = `v3` with negative stride.**  Vertical qpel_l is the mirror
//!   of qpel_r: `v3(dst + (h-1)*s, src + (h+1)*s, -s)` computes it.  For
//!   8-wide: `dst + 7*s, src + 8*s`; 16-wide: `dst + 15*s, src + 16*s`.
//! * **`pavgb` average.**  `op_avgN(a, b) = (a + cm[(b+round)>>shift] + 1)
//!   >> 1` is exactly `pavgb(a, cm[...])`; the SIMD stores use
//!   `_mm_avg_epu8` / `_mm256_avg_epu8` semantics via `_mm_avg_epu8`.
//! * **`packuswb` == `cm[]`.**  After the shift the value is in
//!   `[-255*10/8 .. 255*138/8]`; `packuswb` (signed saturating pack to
//!   unsigned byte) and `av_clip_uint8` agree on that whole range.
//! * **13-tap read contract.**  The C `cavs_filt8_v_*` / `cavs_filt8_hv_*`
//!   load *all* thirteen taps (`src[-2*stride .. 10*stride]`,
//!   `src[-2 .. 10]`) into locals before the output lines, even for the
//!   hpel sets that only use four of them.  The buffer contract below
//!   therefore covers the full 13-tap range; the SIMD kernels read a
//!   subset (never more).
//!
//! # Buffer contract
//!
//! All safe entry points take `(dst, dst_off, src, src_off, stride)` where
//! `dst[dst_off]` / `src[src_off]` is the **block top-left** pixel and
//! `stride` is the row stride in bytes (`>= 1`).  The source region must
//! cover the C reference's read rectangle relative to the block origin:
//!
//! * horizontal filters (modes 1,2,3): rows `0..h-1`, cols `-2..=w+2`;
//! * vertical filters (modes 4,8,12): rows `-2..=h+2`, cols `0..=w-1`;
//! * 2-D filters (all other modes): rows `-2..=h+2`, cols `-2..=w+2`.
//!
//! The destination must cover rows `0..h-1`, cols `0..=w-1` (for `avg`
//! those bytes are also read).  Violations panic (never over-read/write).
//! The SIMD kernels are `pub unsafe` and take raw pointers + `isize`
//! stride (so `mc01`'s negative stride works); their SAFETY comments state
//! the same contract.
//!
//! # Dispatch
//!
//! Every public entry point is runtime-dispatched: AVX2 (16-wide) ->
//! SSE2 (8-wide / 16-wide via two 8-wide calls) -> scalar C reference.
//! Dispatch honours the `rustmpeg_util::cpu` force/mask overrides
//! (`av_force_cpu_flags` / `av_set_cpu_flags_mask`), mirroring
//! `av_get_cpu_flags` — tests force the scalar path by masking the flags.

// The kernels are a 1:1 translation of the x86 asm / C reference: the
// identifiers mirror the asm registers (`m0`, `m1`, ...), the
// unsigned/sign casts are the C semantics (including the `int16_t` temp
// truncation), and the raw-pointer casts are the unaligned `movh` loads.
// The pedantic lints below are inherent to that translation.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr,
    clippy::wildcard_imports,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::doc_markdown,
    clippy::semicolon_if_nothing_returned,
    clippy::missing_panics_doc
)]

#[cfg(target_arch = "x86_64")]
use crate::dispatch::{has_avx2, has_sse2};

// ---------------------------------------------------------------- constants

/// `CAVS_SUBPIX(put_, op_put1, hpel, 0, -1, 5, 5, -1, 0)`.
const HPEL: [i32; 6] = [0, -1, 5, 5, -1, 0];
/// `CAVS_SUBPIX(put_, op_put2, qpel_l, -1, -2, 96, 42, -7, 0)`.
const QPEL_L: [i32; 6] = [-1, -2, 96, 42, -7, 0];
/// `CAVS_SUBPIX(put_, op_put2, qpel_r, 0, -7, 42, 96, -2, -1)`.
const QPEL_R: [i32; 6] = [0, -7, 42, 96, -2, -1];

/// One entry of the 16-entry qpel table (`CAVS_MC` + the `CAVS_SUBPIX*`
/// invocations).  `full` is the `FULL` flag of `CAVS_SUBPIX_HV` (the
/// `egpr` variants add `64 * src2`).
struct QpelOp {
    h: Option<[i32; 6]>,
    v: Option<[i32; 6]>,
    shift: u32,
    round: i32,
    full: bool,
    full_dy: usize,
    full_dx: usize,
}

/// `QPEL_OPS[mode]` with `mode = (mx & 3) + 4 * (my & 3)`.
const QPEL_OPS: [QpelOp; 16] = [
    // 0: mc00 (full-pel copy / average)
    QpelOp { h: None, v: None, shift: 0, round: 0, full: false, full_dy: 0, full_dx: 0 },
    // 1: mc10 h qpel_l
    QpelOp { h: Some(QPEL_L), v: None, shift: 7, round: 64, full: false, full_dy: 0, full_dx: 0 },
    // 2: mc20 h hpel
    QpelOp { h: Some(HPEL), v: None, shift: 3, round: 4, full: false, full_dy: 0, full_dx: 0 },
    // 3: mc30 h qpel_r
    QpelOp { h: Some(QPEL_R), v: None, shift: 7, round: 64, full: false, full_dy: 0, full_dx: 0 },
    // 4: mc01 v qpel_l
    QpelOp { h: None, v: Some(QPEL_L), shift: 7, round: 64, full: false, full_dy: 0, full_dx: 0 },
    // 5: mc11 hv egpr (full, src2 = src)
    QpelOp { h: Some(HPEL), v: Some(HPEL), shift: 7, round: 64, full: true, full_dy: 0, full_dx: 0 },
    // 6: mc21 hv ff (h hpel, v qpel_l)
    QpelOp { h: Some(HPEL), v: Some(QPEL_L), shift: 10, round: 512, full: false, full_dy: 0, full_dx: 0 },
    // 7: mc31 hv egpr (full, src2 = src + 1)
    QpelOp { h: Some(HPEL), v: Some(HPEL), shift: 7, round: 64, full: true, full_dy: 0, full_dx: 1 },
    // 8: mc02 v hpel
    QpelOp { h: None, v: Some(HPEL), shift: 3, round: 4, full: false, full_dy: 0, full_dx: 0 },
    // 9: mc12 hv ii (h qpel_l, v hpel)
    QpelOp { h: Some(QPEL_L), v: Some(HPEL), shift: 10, round: 512, full: false, full_dy: 0, full_dx: 0 },
    // 10: mc22 hv jj (h hpel, v hpel)
    QpelOp { h: Some(HPEL), v: Some(HPEL), shift: 6, round: 32, full: false, full_dy: 0, full_dx: 0 },
    // 11: mc32 hv kk (h qpel_r, v hpel)
    QpelOp { h: Some(QPEL_R), v: Some(HPEL), shift: 10, round: 512, full: false, full_dy: 0, full_dx: 0 },
    // 12: mc03 v qpel_r
    QpelOp { h: None, v: Some(QPEL_R), shift: 7, round: 64, full: false, full_dy: 0, full_dx: 0 },
    // 13: mc13 hv egpr (full, src2 = src + stride)
    QpelOp { h: Some(HPEL), v: Some(HPEL), shift: 7, round: 64, full: true, full_dy: 1, full_dx: 0 },
    // 14: mc23 hv qq (h hpel, v qpel_r)
    QpelOp { h: Some(HPEL), v: Some(QPEL_R), shift: 10, round: 512, full: false, full_dy: 0, full_dx: 0 },
    // 15: mc33 hv egpr (full, src2 = src + stride + 1)
    QpelOp { h: Some(HPEL), v: Some(HPEL), shift: 7, round: 64, full: true, full_dy: 1, full_dx: 1 },
];

// ---------------------------------------------------------------- validation

/// Assert that the source rectangle `[row_lo..=row_hi] x [col_lo..=col_hi]`
/// (relative to the block origin at `src[src_off]`) is inside `src`.
#[inline]
fn validate_range(
    src: &[u8],
    src_off: usize,
    stride: usize,
    row_lo: isize,
    row_hi: isize,
    col_lo: isize,
    col_hi: isize,
) {
    assert!(stride >= 1, "cavs_qpel: stride must be >= 1");
    let st = stride as isize;
    let base = src_off as isize;
    let lo = base + row_lo * st + col_lo;
    let hi = base + row_hi * st + col_hi;
    assert!(lo >= 0, "cavs_qpel: src read before buffer (offset {lo})");
    assert!(
        hi < src.len() as isize,
        "cavs_qpel: src read past buffer (offset {hi}, len {})",
        src.len()
    );
}

/// Assert that an `h x w` destination block at `dst[dst_off]` is inside
/// `dst` (rows `0..h-1`, cols `0..w-1`).
#[inline]
fn validate_dst(dst: &[u8], dst_off: usize, stride: usize, h: usize, w: usize) {
    assert!(stride >= 1, "cavs_qpel: stride must be >= 1");
    if h > 0 && w > 0 {
        let hi = dst_off as isize + (h - 1) as isize * stride as isize + (w - 1) as isize;
        assert!(
            hi < dst.len() as isize,
            "cavs_qpel: dst write past buffer (offset {hi}, len {})",
            dst.len()
        );
    }
}

/// Validate the C read/write rectangle for `mode` over an `size x size`
/// block.
#[inline]
fn validate_mode(
    dst: &[u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    mode: usize,
) {
    let h = size as isize;
    let w = size as isize;
    let (row_lo, row_hi, col_lo, col_hi) = match mode {
        0 => (0, h - 1, 0, w - 1),
        1..=3 => (0, h - 1, -2, w + 2),
        4 | 8 | 12 => (-2, h + 2, 0, w - 1),
        _ => (-2, h + 2, -2, w + 2),
    };
    validate_range(src, src_off, stride, row_lo, row_hi, col_lo, col_hi);
    validate_dst(dst, dst_off, stride, size, size);
}

// ---------------------------------------------------------------- scalar

/// `av_clip_uint8` (`ff_crop_tab + MAX_NEG_CROP`).
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `op_putN` / `op_avgN`: clip the rounded shift, then optionally
/// rounded-average into the destination (`pavgb`).
#[inline]
fn op_out(cur: u8, v: i32, avg: bool) -> u8 {
    let n = clip_u8(v);
    if avg {
        ((cur as u32 + n as u32 + 1) >> 1) as u8
    } else {
        n
    }
}

/// `ff_put/avg_cavs_qpel8_h_sse2` scalar reference: horizontal hpel
/// (`mc20`), `h` rows of 8 pixels.
///
/// `dst[i] = clip((5*(src[i]+src[i+1]) - src[i-1] - src[i+2] + 4) >> 3)`,
/// optionally `pavgb`'d into the destination.
pub fn cavs_qpel8_h_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
    avg: bool,
) {
    if h == 0 {
        return;
    }
    validate_range(src, src_off, stride, 0, h as isize - 1, -2, 10);
    validate_dst(dst, dst_off, stride, h, 8);
    let st = stride as isize;
    let base = src_off as isize;
    for y in 0..h {
        for x in 0..8 {
            let mut b = 0i32;
            for (k, &c) in HPEL.iter().enumerate() {
                b += c
                    * src[(base + y as isize * st + x as isize + k as isize - 2) as usize]
                        as i32;
            }
            let v = (b + 4) >> 3;
            let pos = dst_off + y * stride + x;
            dst[pos] = op_out(dst[pos], v, avg);
        }
    }
}

/// `ff_put/avg_cavs_qpel8_v2_sse2` scalar reference: vertical hpel
/// (`mc02`), `h` rows of 8 pixels.
///
/// `dst[y] = clip((5*(s[y]+s[y+1]) - s[y-1] - s[y+2] + 4) >> 3)`.
pub fn cavs_qpel8_v2_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
    avg: bool,
) {
    if h == 0 {
        return;
    }
    validate_range(src, src_off, stride, -2, h as isize + 2, 0, 7);
    validate_dst(dst, dst_off, stride, h, 8);
    let st = stride as isize;
    let base = src_off as isize;
    for y in 0..h {
        for x in 0..8 {
            let mut b = 0i32;
            for (k, &c) in HPEL.iter().enumerate() {
                b += c
                    * src[(base + (y as isize + k as isize - 2) * st + x as isize) as usize]
                        as i32;
            }
            let v = (b + 4) >> 3;
            let pos = dst_off + y * stride + x;
            dst[pos] = op_out(dst[pos], v, avg);
        }
    }
}

/// `ff_put/avg_cavs_qpel8_v3_sse2` scalar reference: vertical qpel_r
/// (`mc03`), `h` rows of 8 pixels.
///
/// `dst[y] = clip((42*s[y] + 96*s[y+1] - 7*s[y-1] - 2*s[y+2] - s[y+3]
/// + 64) >> 7)`.
pub fn cavs_qpel8_v3_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
    avg: bool,
) {
    if h == 0 {
        return;
    }
    validate_range(src, src_off, stride, -2, h as isize + 2, 0, 7);
    validate_dst(dst, dst_off, stride, h, 8);
    let st = stride as isize;
    let base = src_off as isize;
    for y in 0..h {
        for x in 0..8 {
            let mut b = 0i32;
            for (k, &c) in QPEL_R.iter().enumerate() {
                b += c
                    * src[(base + (y as isize + k as isize - 2) * st + x as isize) as usize]
                        as i32;
            }
            let v = (b + 64) >> 7;
            let pos = dst_off + y * stride + x;
            dst[pos] = op_out(dst[pos], v, avg);
        }
    }
}

/// `ff_put/avg_cavs_qpel8_mc01_sse2` scalar reference: vertical qpel_l
/// (`mc01`), 8 rows of 8 pixels.
///
/// `dst[y] = clip((96*s[y] + 42*s[y+1] - s[y-2] - 2*s[y-1] - 7*s[y+2]
/// + 64) >> 7)`.
pub fn cavs_qpel8_mc01_scalar(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    avg: bool,
) {
    validate_range(src, src_off, stride, -2, 10, 0, 7);
    validate_dst(dst, dst_off, stride, 8, 8);
    let st = stride as isize;
    let base = src_off as isize;
    for y in 0..8 {
        for x in 0..8 {
            let mut b = 0i32;
            for (k, &c) in QPEL_L.iter().enumerate() {
                b += c
                    * src[(base + (y as isize + k as isize - 2) * st + x as isize) as usize]
                        as i32;
            }
            let v = (b + 64) >> 7;
            let pos = dst_off + y * stride + x;
            dst[pos] = op_out(dst[pos], v, avg);
        }
    }
}

/// One 8x8 block of the generic C reference for the modes without a
/// dedicated scalar kernel (the `hv` 2-D filters and horizontal
/// `qpel_l`/`qpel_r`).  Caller must have validated the read/write range.
fn cavs_qpel8_generic(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    avg: bool,
    mode: usize,
) {
    let op = &QPEL_OPS[mode];
    let st = stride as isize;
    let base = src_off as isize;
    match (op.h, op.v) {
        (Some(hc), None) => {
            for y in 0..8 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in hc.iter().enumerate() {
                        b += c
                            * src[(base + y as isize * st + x as isize + k as isize - 2)
                                as usize]
                                as i32;
                    }
                    let v = (b + op.round) >> op.shift;
                    let pos = dst_off + y * stride + x;
                    dst[pos] = op_out(dst[pos], v, avg);
                }
            }
        }
        (None, Some(vc)) => {
            for y in 0..8 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in vc.iter().enumerate() {
                        b += c
                            * src[(base + (y as isize + k as isize - 2) * st + x as isize)
                                as usize]
                                as i32;
                    }
                    let v = (b + op.round) >> op.shift;
                    let pos = dst_off + y * stride + x;
                    dst[pos] = op_out(dst[pos], v, avg);
                }
            }
        }
        (Some(hc), Some(vc)) => {
            // CAVS_SUBPIX_HV: horizontal pass into int16_t temp[13][8].
            // The C assignment truncates to int16_t (wraps for the
            // qpel_l/qpel_r horizontal sets) — reproduce with `as i16`.
            let mut temp = [[0i16; 8]; 13];
            for r in 0..13 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in hc.iter().enumerate() {
                        b += c
                            * src[(base + (r as isize - 2) * st + x as isize + k as isize - 2)
                                as usize]
                                as i32;
                    }
                    temp[r][x] = b as i16;
                }
            }
            for y in 0..8 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in vc.iter().enumerate() {
                        b += c * temp[y + k][x] as i32;
                    }
                    if op.full {
                        b += 64
                            * src[(base
                                + (y as isize + op.full_dy as isize) * st
                                + x as isize
                                + op.full_dx as isize) as usize]
                                as i32;
                    }
                    let v = (b + op.round) >> op.shift;
                    let pos = dst_off + y * stride + x;
                    dst[pos] = op_out(dst[pos], v, avg);
                }
            }
        }
        (None, None) => {}
    }
}

/// Full C reference (`libavcodec/cavsdsp.c`): every one of the 16 qpel
/// modes, for `size` 8 or 16, put or avg.  This is the differential oracle
/// and the scalar fallback for every dispatch path.
///
/// `mode = (mx & 3) + 4 * (my & 3)`; `size` is the block width/height.
///
/// # Panics
///
/// Panics if `size` is not 8/16, `mode >= 16`, or the source/destination
/// rectangles (see the module docs) are out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn cavs_qpel_c(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    avg: bool,
    mode: usize,
) {
    assert!(size == 8 || size == 16, "cavs_qpel_c: size must be 8 or 16");
    assert!(mode < 16, "cavs_qpel_c: mode must be < 16");
    if size == 16 {
        // cavs_filt16_*: four 8x8 quadrants (CAVS_SUBPIX* 16-wide wrappers).
        for dy in 0..2 {
            for dx in 0..2 {
                let doff = dst_off + dy * 8 * stride + dx * 8;
                let soff = src_off + dy * 8 * stride + dx * 8;
                cavs_qpel8_c(dst, doff, src, soff, stride, avg, mode);
            }
        }
    } else {
        cavs_qpel8_c(dst, dst_off, src, src_off, stride, avg, mode);
    }
}

/// One 8x8 block of the C reference (validates then dispatches).
fn cavs_qpel8_c(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    avg: bool,
    mode: usize,
) {
    match mode {
        0 => {
            validate_range(src, src_off, stride, 0, 7, 0, 7);
            validate_dst(dst, dst_off, stride, 8, 8);
            // ff_put/avg_pixels8x8_c
            for y in 0..8 {
                for x in 0..8 {
                    let v = src[src_off + y * stride + x];
                    let pos = dst_off + y * stride + x;
                    dst[pos] = op_out(dst[pos], v as i32, avg);
                }
            }
        }
        2 => cavs_qpel8_h_scalar(dst, dst_off, src, src_off, stride, 8, avg),
        8 => cavs_qpel8_v2_scalar(dst, dst_off, src, src_off, stride, 8, avg),
        12 => cavs_qpel8_v3_scalar(dst, dst_off, src, src_off, stride, 8, avg),
        4 => cavs_qpel8_mc01_scalar(dst, dst_off, src, src_off, stride, avg),
        _ => {
            validate_mode(dst, dst_off, src, src_off, stride, 8, mode);
            cavs_qpel8_generic(dst, dst_off, src, src_off, stride, avg, mode);
        }
    }
}

// ---------------------------------------------------------------- dispatch

/// Runtime-dispatched CAVS qpel motion compensation, mirroring
/// `ff_cavsdsp_init`'s `put/avg_cavs_qpel_pixels_tab[size][mode]`.
///
/// AVX2 (16-wide) -> SSE2 (8-wide; 16-wide via two 8-wide calls) -> scalar
/// C reference.  Honours the `rustmpeg_util::cpu` force/mask overrides.
///
/// # Panics
///
/// Panics if the source/destination rectangles (see the module docs) are
/// out of bounds, `size` is not 8/16, `mode >= 16` or `stride == 0`.
#[allow(clippy::too_many_arguments)]
pub fn cavs_qpel(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    avg: bool,
    mode: usize,
) {
    assert!(size == 8 || size == 16, "cavs_qpel: size must be 8 or 16");
    assert!(mode < 16, "cavs_qpel: mode must be < 16");
    if avg {
        cavs_qpel_dispatch::<true>(dst, dst_off, src, src_off, stride, size, mode);
    } else {
        cavs_qpel_dispatch::<false>(dst, dst_off, src, src_off, stride, size, mode);
    }
}

#[inline]
fn cavs_qpel_dispatch<const AVG: bool>(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    mode: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let sse2_ok = has_sse2() && std::is_x86_feature_detected!("sse2");
        let avx2_ok = has_avx2() && std::is_x86_feature_detected!("avx2");
        // Only modes 2 (h hpel), 8 (v hpel), 12 (v qpel_r) and 4 (v
        // qpel_l) have SIMD kernels; everything else is scalar.
        if matches!(mode, 2 | 8 | 12 | 4) {
            if size == 8 && sse2_ok {
                validate_mode(dst, dst_off, src, src_off, stride, 8, mode);
                // SAFETY: `validate_mode` proved the whole C read/write
                // rectangle is inside the slices; SSE2 is available.
                unsafe {
                    let dp = dst.as_mut_ptr().add(dst_off);
                    let sp = src.as_ptr().add(src_off);
                    let st = stride as isize;
                    match mode {
                        2 => cavs_qpel8_h_sse2::<AVG>(dp, sp, st, 8),
                        8 => cavs_qpel8_v2_sse2::<AVG>(dp, sp, st, 8),
                        12 => cavs_qpel8_v3_sse2::<AVG>(dp, sp, st, 8),
                        // mc01 = v3 with negative stride (QPEL_CAVS_XMM).
                        _ => cavs_qpel8_v3_sse2::<AVG>(
                            dp.add(7 * stride),
                            sp.add(8 * stride),
                            -st,
                            8,
                        ),
                    }
                }
                return;
            }
            if size == 16 && avx2_ok {
                validate_mode(dst, dst_off, src, src_off, stride, 16, mode);
                // SAFETY: as above; AVX2 is available.
                unsafe {
                    let dp = dst.as_mut_ptr().add(dst_off);
                    let sp = src.as_ptr().add(src_off);
                    let st = stride as isize;
                    match mode {
                        2 => cavs_qpel16_h_avx2::<AVG>(dp, sp, st, 16),
                        8 => cavs_qpel16_v2_avx2::<AVG>(dp, sp, st, 16),
                        12 => cavs_qpel16_v3_avx2::<AVG>(dp, sp, st, 16),
                        _ => cavs_qpel16_v3_avx2::<AVG>(
                            dp.add(15 * stride),
                            sp.add(16 * stride),
                            -st,
                            16,
                        ),
                    }
                }
                return;
            }
            if size == 16 && sse2_ok {
                // QPEL_CAVS_XMM: two 8-wide calls with h = 16.
                validate_mode(dst, dst_off, src, src_off, stride, 16, mode);
                // SAFETY: as above; SSE2 is available.
                unsafe {
                    let dp = dst.as_mut_ptr().add(dst_off);
                    let sp = src.as_ptr().add(src_off);
                    let st = stride as isize;
                    match mode {
                        2 => {
                            cavs_qpel8_h_sse2::<AVG>(dp, sp, st, 16);
                            cavs_qpel8_h_sse2::<AVG>(dp.add(8), sp.add(8), st, 16);
                        }
                        8 => {
                            cavs_qpel8_v2_sse2::<AVG>(dp, sp, st, 16);
                            cavs_qpel8_v2_sse2::<AVG>(dp.add(8), sp.add(8), st, 16);
                        }
                        12 => {
                            cavs_qpel8_v3_sse2::<AVG>(dp, sp, st, 16);
                            cavs_qpel8_v3_sse2::<AVG>(dp.add(8), sp.add(8), st, 16);
                        }
                        _ => {
                            // mc01_16 = mc03_16(dst + 15s, src + 16s, -s)
                            // and mc03_16 is two 8-wide v3 calls.
                            cavs_qpel8_v3_sse2::<AVG>(
                                dp.add(15 * stride),
                                sp.add(16 * stride),
                                -st,
                                16,
                            );
                            cavs_qpel8_v3_sse2::<AVG>(
                                dp.add(15 * stride + 8),
                                sp.add(16 * stride + 8),
                                -st,
                                16,
                            );
                        }
                    }
                }
                return;
            }
        }
    }
    cavs_qpel_c(dst, dst_off, src, src_off, stride, size, AVG, mode);
}

/// Generate the FFmpeg-named fixed-size dispatch wrappers.
macro_rules! cavs_qpel_dispatch_fn {
    ($name:ident, $mode:expr, $size:expr, $avg:expr) => {
        pub fn $name(
            dst: &mut [u8],
            dst_off: usize,
            src: &[u8],
            src_off: usize,
            stride: usize,
        ) {
            cavs_qpel(dst, dst_off, src, src_off, stride, $size, $avg, $mode);
        }
    };
}

// 8-wide fixed-size entry points (h = 8), put then avg.
cavs_qpel_dispatch_fn!(put_cavs_qpel8_mc20, 2, 8, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel8_mc20, 2, 8, true);
cavs_qpel_dispatch_fn!(put_cavs_qpel8_mc02, 8, 8, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel8_mc02, 8, 8, true);
cavs_qpel_dispatch_fn!(put_cavs_qpel8_mc03, 12, 8, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel8_mc03, 12, 8, true);
cavs_qpel_dispatch_fn!(put_cavs_qpel8_mc01, 4, 8, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel8_mc01, 4, 8, true);

// 16-wide fixed-size entry points (h = 16), put then avg.
cavs_qpel_dispatch_fn!(put_cavs_qpel16_mc20, 2, 16, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel16_mc20, 2, 16, true);
cavs_qpel_dispatch_fn!(put_cavs_qpel16_mc02, 8, 16, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel16_mc02, 8, 16, true);
cavs_qpel_dispatch_fn!(put_cavs_qpel16_mc03, 12, 16, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel16_mc03, 12, 16, true);
cavs_qpel_dispatch_fn!(put_cavs_qpel16_mc01, 4, 16, false);
cavs_qpel_dispatch_fn!(avg_cavs_qpel16_mc01, 4, 16, true);

/// `ff_put_cavs_qpel8_h_sse2`: horizontal hpel, `h` rows (put).
pub fn put_cavs_qpel8_h(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        validate_range(src, src_off, stride, 0, h as isize - 1, -2, 10);
        validate_dst(dst, dst_off, stride, h, 8);
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            cavs_qpel8_h_sse2::<false>(
                dst.as_mut_ptr().add(dst_off),
                src.as_ptr().add(src_off),
                stride as isize,
                h,
            )
        };
        return;
    }
    cavs_qpel8_h_scalar(dst, dst_off, src, src_off, stride, h, false);
}

/// `ff_avg_cavs_qpel8_h_sse2`: horizontal hpel, `h` rows (avg).
pub fn avg_cavs_qpel8_h(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        validate_range(src, src_off, stride, 0, h as isize - 1, -2, 10);
        validate_dst(dst, dst_off, stride, h, 8);
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            cavs_qpel8_h_sse2::<true>(
                dst.as_mut_ptr().add(dst_off),
                src.as_ptr().add(src_off),
                stride as isize,
                h,
            )
        };
        return;
    }
    cavs_qpel8_h_scalar(dst, dst_off, src, src_off, stride, h, true);
}

/// `ff_put_cavs_qpel8_v2_sse2`: vertical hpel, `h` rows (put).
pub fn put_cavs_qpel8_v2(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        validate_range(src, src_off, stride, -2, h as isize + 2, 0, 7);
        validate_dst(dst, dst_off, stride, h, 8);
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            cavs_qpel8_v2_sse2::<false>(
                dst.as_mut_ptr().add(dst_off),
                src.as_ptr().add(src_off),
                stride as isize,
                h,
            )
        };
        return;
    }
    cavs_qpel8_v2_scalar(dst, dst_off, src, src_off, stride, h, false);
}

/// `ff_avg_cavs_qpel8_v2_sse2`: vertical hpel, `h` rows (avg).
pub fn avg_cavs_qpel8_v2(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        validate_range(src, src_off, stride, -2, h as isize + 2, 0, 7);
        validate_dst(dst, dst_off, stride, h, 8);
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            cavs_qpel8_v2_sse2::<true>(
                dst.as_mut_ptr().add(dst_off),
                src.as_ptr().add(src_off),
                stride as isize,
                h,
            )
        };
        return;
    }
    cavs_qpel8_v2_scalar(dst, dst_off, src, src_off, stride, h, true);
}

/// `ff_put_cavs_qpel8_v3_sse2`: vertical qpel_r, `h` rows (put).
pub fn put_cavs_qpel8_v3(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        validate_range(src, src_off, stride, -2, h as isize + 2, 0, 7);
        validate_dst(dst, dst_off, stride, h, 8);
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            cavs_qpel8_v3_sse2::<false>(
                dst.as_mut_ptr().add(dst_off),
                src.as_ptr().add(src_off),
                stride as isize,
                h,
            )
        };
        return;
    }
    cavs_qpel8_v3_scalar(dst, dst_off, src, src_off, stride, h, false);
}

/// `ff_avg_cavs_qpel8_v3_sse2`: vertical qpel_r, `h` rows (avg).
pub fn avg_cavs_qpel8_v3(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && std::is_x86_feature_detected!("sse2") {
        validate_range(src, src_off, stride, -2, h as isize + 2, 0, 7);
        validate_dst(dst, dst_off, stride, h, 8);
        // SAFETY: validated above; SSE2 is available.
        unsafe {
            cavs_qpel8_v3_sse2::<true>(
                dst.as_mut_ptr().add(dst_off),
                src.as_ptr().add(src_off),
                stride as isize,
                h,
            )
        };
        return;
    }
    cavs_qpel8_v3_scalar(dst, dst_off, src, src_off, stride, h, true);
}

// ---------------------------------------------------------------- SSE2

/// `op_puth` / `op_avgh` store: 8 bytes, optionally `pavgb`'d into the
/// destination.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn op_store_sse2<const AVG: bool>(d: *mut u8, v: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: 8 writable bytes at `d`; `AVG` additionally reads them.
    unsafe {
        if AVG {
            let cur = _mm_loadl_epi64(d as *const __m128i);
            let a = _mm_avg_epu8(v, cur);
            _mm_storel_epi64(d as *mut __m128i, a);
        } else {
            _mm_storel_epi64(d as *mut __m128i, v);
        }
    }
}

/// `ff_put/avg_cavs_qpel8_h_sse2` / `ff_put/avg_cavs_qpel8_mc20_sse2`:
/// horizontal hpel, `h` rows of 8 pixels.  Faithful SSE2 translation of
/// `CAVS_QPEL_H` (`movh` + `punpcklbw` zero-extension, `paddw`,
/// `pmullw`, `psraw 3`, `packuswb`, `pavgb`).
///
/// # Safety
///
/// SSE2 must be available.  Every byte read (`src + y*stride + [-1, 9]`)
/// and written (`dst + y*stride + [0, 7]`) for `y in 0..h` must be valid;
/// `dst`/`src` must be valid for their lengths.  `stride` may be negative
/// only if the caller guarantees the corresponding rows are valid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn cavs_qpel8_h_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE2 and the full read/write rectangle
    // (see the function docs).  All loads/stores are unaligned (`movh`
    // semantics); the asm's `mova` constant loads are replaced by
    // `_mm_set1_epi16` (identical values, no alignment requirement).
    unsafe {
        let zero = _mm_setzero_si128();
        let four = _mm_set1_epi16(4);
        let five = _mm_set1_epi16(5);
        let mut d = dst;
        let mut s = src;
        for _ in 0..h {
            // movh m0, [r1] / movh m1, [r1+1] / punpcklbw m0/m1, m5
            let m0 = _mm_unpacklo_epi8(_mm_loadl_epi64(s as *const __m128i), zero);
            let m1 = _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(1) as *const __m128i), zero);
            // paddw m0, m1
            let m0 = _mm_add_epi16(m0, m1);
            // movh m1, [r1-1] / movh m2, [r1+2] / punpcklbw
            let m1 = _mm_unpacklo_epi8(_mm_loadl_epi64(s.sub(1) as *const __m128i), zero);
            let m2 = _mm_unpacklo_epi8(_mm_loadl_epi64(s.add(2) as *const __m128i), zero);
            // pmullw m0, pw_5 / paddw m0, pw_4 / paddw m1, m2 / psubw / psraw 3
            let m0 = _mm_mullo_epi16(m0, five);
            let m0 = _mm_add_epi16(m0, four);
            let m1 = _mm_add_epi16(m1, m2);
            let m0 = _mm_sub_epi16(m0, m1);
            let m0 = _mm_srai_epi16(m0, 3);
            // packuswb m0, m5
            let m0 = _mm_packus_epi16(m0, zero);
            // SAFETY: 8 readable+writable bytes at `d` (AVG reads them).
            op_store_sse2::<AVG>(d, m0);
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

/// `ff_put/avg_cavs_qpel8_v2_sse2` / `..._mc02_sse2`: vertical hpel, `h`
/// rows of 8 pixels.  Faithful SSE2 translation of `CAVS_QPEL_MC02` /
/// `FILT_V`.
///
/// The asm unrolls 4 rows per iteration and rotates register *names* with
/// `SWAP 0,1,2,3`; semantically that is the 1-row sliding window below
/// (bit-identical, and it additionally handles `h % 4 != 0`).
///
/// # Safety
///
/// SSE2 must be available.  Every byte read (`src + y*stride + [0, 7]`
/// for `y in -1..=h+1`) and written (`dst + y*stride + [0, 7]` for
/// `y in 0..h`) must be valid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn cavs_qpel8_v2_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: usize,
) {
    use core::arch::x86_64::*;
    if h == 0 {
        return;
    }
    // SAFETY: caller guarantees SSE2 and the read/write rectangle.
    unsafe {
        let zero = _mm_setzero_si128();
        let four = _mm_set1_epi16(4);
        let five = _mm_set1_epi16(5);
        let st = stride;
        // movh m1, [r1] / sub r1, r2 / movh m0, [r1] / lea r1, [r1+2*r2]
        // movh m2, [r1] / add r1, r2  ->  m1 = row0, m0 = row-1, m2 = row1,
        // r1 = row2.
        let mut m1 = _mm_unpacklo_epi8(_mm_loadl_epi64(src as *const __m128i), zero);
        let mut m0 = _mm_unpacklo_epi8(_mm_loadl_epi64(src.offset(-st) as *const __m128i), zero);
        let mut m2 = _mm_unpacklo_epi8(_mm_loadl_epi64(src.offset(st) as *const __m128i), zero);
        let mut s = src.offset(2 * st);
        let mut d = dst;
        for _ in 0..h {
            // FILT_V: movh m3, [r1] / punpcklbw m3, m7
            let m3 = _mm_unpacklo_epi8(_mm_loadl_epi64(s as *const __m128i), zero);
            // mova m4, m1 / paddw m4, m2 / paddw m0, m3 / add r1, r2
            let m4 = _mm_add_epi16(m1, m2);
            m0 = _mm_add_epi16(m0, m3);
            s = s.offset(st);
            // pmullw m4, pw_5 / psubw m4, m0 / paddw m4, pw_4 / psraw 3
            let m4 = _mm_mullo_epi16(m4, five);
            let m4 = _mm_sub_epi16(m4, m0);
            let m4 = _mm_add_epi16(m4, four);
            let m4 = _mm_srai_epi16(m4, 3);
            let m4 = _mm_packus_epi16(m4, zero);
            // SAFETY: 8 readable+writable bytes at `d`.
            op_store_sse2::<AVG>(d, m4);
            d = d.offset(st);
            // SWAP 0, 1, 2, 3 (left rotation; old m0 is discarded)
            m0 = m1;
            m1 = m2;
            m2 = m3;
        }
    }
}

/// `ff_put/avg_cavs_qpel8_v3_sse2` / `..._mc03_sse2`: vertical qpel_r,
/// `h` rows of 8 pixels.  Faithful SSE2 translation of `CAVS_QPEL_MC03` /
/// `FILT_V3` (including the `psubusw` + `psrlw` saturating rescale, see
/// the module docs).
///
/// # Safety
///
/// SSE2 must be available.  Every byte read (`src + y*stride + [0, 7]`
/// for `y in -1..=h+2`) and written (`dst + y*stride + [0, 7]` for
/// `y in 0..h`) must be valid.  Negative `stride` implements `mc01`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn cavs_qpel8_v3_sse2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: usize,
) {
    use core::arch::x86_64::*;
    if h == 0 {
        return;
    }
    // SAFETY: caller guarantees SSE2 and the read/write rectangle.
    unsafe {
        let zero = _mm_setzero_si128();
        let seven = _mm_set1_epi16(7);
        let c42 = _mm_set1_epi16(42);
        let c96 = _mm_set1_epi16(96);
        let c64 = _mm_set1_epi16(64);
        let st = stride;
        // movh m1, [r1] / movh m2, [r1+r2] / movh m3, [r1+2*r2] / sub r1, r2
        // movh m0, [r1] / lea r1, [r1+4*r2]  ->  m1 = row0, m2 = row1,
        // m3 = row2, m0 = row-1, r1 = row3.
        let mut m1 = _mm_unpacklo_epi8(_mm_loadl_epi64(src as *const __m128i), zero);
        let mut m2 = _mm_unpacklo_epi8(_mm_loadl_epi64(src.offset(st) as *const __m128i), zero);
        let mut m3 = _mm_unpacklo_epi8(_mm_loadl_epi64(src.offset(2 * st) as *const __m128i), zero);
        let mut m0 = _mm_unpacklo_epi8(_mm_loadl_epi64(src.offset(-st) as *const __m128i), zero);
        let mut s = src.offset(3 * st);
        let mut d = dst;
        for _ in 0..h {
            // FILT_V3: pmullw m0, pw_7 / movh m4, [r1] / mova m5, m1 /
            // mova m6, m2 / pmullw m5, pw_42 / pmullw m6, pw_96
            let m4 = _mm_unpacklo_epi8(_mm_loadl_epi64(s as *const __m128i), zero);
            let m0w = _mm_mullo_epi16(m0, seven);
            let m5 = _mm_mullo_epi16(m1, c42);
            let m6 = _mm_mullo_epi16(m2, c96);
            // paddw m0, m3 / add r1, r2 / paddw m0, m3 / paddw m5, m6
            let m0w = _mm_add_epi16(m0w, m3);
            s = s.offset(st);
            let m0w = _mm_add_epi16(m0w, m3);
            let m5 = _mm_add_epi16(m5, m6);
            // paddw m0, m4 / psubusw m5, m0 / paddw m5, pw_64 / psrlw 7
            let m0w = _mm_add_epi16(m0w, m4);
            let m5 = _mm_subs_epu16(m5, m0w);
            let m5 = _mm_add_epi16(m5, c64);
            let m5 = _mm_srli_epi16(m5, 7);
            let m5 = _mm_packus_epi16(m5, zero);
            // SAFETY: 8 readable+writable bytes at `d`.
            op_store_sse2::<AVG>(d, m5);
            d = d.offset(st);
            // SWAP 0, 1, 2, 3, 4 (left rotation; old m0 is discarded)
            m0 = m1;
            m1 = m2;
            m2 = m3;
            m3 = m4;
        }
    }
}

// ---------------------------------------------------------------- AVX2

/// Pack 16 unsigned 16-bit lanes (each `0..=255`) into 16 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn packus16(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 is available.  `packus_epi16(v, v)` duplicates the two
    // 128-bit lanes; `permute4x64_epi64(.., 0x08)` compacts them to
    // `[lane0 bytes, lane1 bytes]`.  These three intrinsics are safe to
    // call (no `unsafe` block required).
    let p = _mm256_packus_epi16(v, v);
    let q = _mm256_permute4x64_epi64(p, 0x08);
    _mm256_castsi256_si128(q)
}

/// 16-byte `op_puth` / `op_avgh` store.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn op_store_avx2<const AVG: bool>(d: *mut u8, v: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: 16 writable bytes at `d`; `AVG` additionally reads them.
    unsafe {
        if AVG {
            let cur = _mm_loadu_si128(d as *const __m128i);
            let a = _mm_avg_epu8(v, cur);
            _mm_storeu_si128(d as *mut __m128i, a);
        } else {
            _mm_storeu_si128(d as *mut __m128i, v);
        }
    }
}

/// AVX2 16-wide horizontal hpel (`mc20`), `h` rows of 16 pixels.
/// Extension of this port (upstream is SSE2-only); bit-exact with the C
/// reference.
///
/// # Safety
///
/// AVX2 must be available.  Every byte read (`src + y*stride + [-1, 17]`)
/// and written (`dst + y*stride + [0, 15]`) for `y in 0..h` must be valid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn cavs_qpel16_h_avx2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 and the read/write rectangle.
    unsafe {
        let four = _mm256_set1_epi16(4);
        let five = _mm256_set1_epi16(5);
        let mut d = dst;
        let mut s = src;
        for _ in 0..h {
            // 16-byte unaligned loads, zero-extended to 16 i16 lanes.
            let a = _mm256_cvtepu8_epi16(_mm_loadu_si128(s as *const __m128i));
            let b = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(1) as *const __m128i));
            let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.sub(1) as *const __m128i));
            let dd = _mm256_cvtepu8_epi16(_mm_loadu_si128(s.add(2) as *const __m128i));
            let ab = _mm256_add_epi16(a, b);
            let ab = _mm256_mullo_epi16(ab, five);
            let ab = _mm256_add_epi16(ab, four);
            let cd = _mm256_add_epi16(c, dd);
            let ab = _mm256_sub_epi16(ab, cd);
            let ab = _mm256_srai_epi16(ab, 3);
            let ab = packus16(ab);
            // SAFETY: 16 readable+writable bytes at `d`.
            op_store_avx2::<AVG>(d, ab);
            d = d.offset(stride);
            s = s.offset(stride);
        }
    }
}

/// AVX2 16-wide vertical hpel (`mc02`), `h` rows of 16 pixels.
///
/// # Safety
///
/// AVX2 must be available.  Every byte read (`src + y*stride + [0, 15]`
/// for `y in -1..=h+1`) and written (`dst + y*stride + [0, 15]` for
/// `y in 0..h`) must be valid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn cavs_qpel16_v2_avx2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: usize,
) {
    use core::arch::x86_64::*;
    if h == 0 {
        return;
    }
    // SAFETY: caller guarantees AVX2 and the read/write rectangle.
    unsafe {
        let four = _mm256_set1_epi16(4);
        let five = _mm256_set1_epi16(5);
        let st = stride;
        let mut m1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src as *const __m128i));
        let mut m0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.offset(-st) as *const __m128i));
        let mut m2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.offset(st) as *const __m128i));
        let mut s = src.offset(2 * st);
        let mut d = dst;
        for _ in 0..h {
            let m3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s as *const __m128i));
            let m4 = _mm256_add_epi16(m1, m2);
            m0 = _mm256_add_epi16(m0, m3);
            s = s.offset(st);
            let m4 = _mm256_mullo_epi16(m4, five);
            let m4 = _mm256_sub_epi16(m4, m0);
            let m4 = _mm256_add_epi16(m4, four);
            let m4 = _mm256_srai_epi16(m4, 3);
            let m4 = packus16(m4);
            // SAFETY: 16 readable+writable bytes at `d`.
            op_store_avx2::<AVG>(d, m4);
            d = d.offset(st);
            m0 = m1;
            m1 = m2;
            m2 = m3;
        }
    }
}

/// AVX2 16-wide vertical qpel_r (`mc03`), `h` rows of 16 pixels.
/// Negative `stride` implements `mc01`.
///
/// # Safety
///
/// AVX2 must be available.  Every byte read (`src + y*stride + [0, 15]`
/// for `y in -1..=h+2`) and written (`dst + y*stride + [0, 15]` for
/// `y in 0..h`) must be valid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn cavs_qpel16_v3_avx2<const AVG: bool>(
    dst: *mut u8,
    src: *const u8,
    stride: isize,
    h: usize,
) {
    use core::arch::x86_64::*;
    if h == 0 {
        return;
    }
    // SAFETY: caller guarantees AVX2 and the read/write rectangle.
    unsafe {
        let seven = _mm256_set1_epi16(7);
        let c42 = _mm256_set1_epi16(42);
        let c96 = _mm256_set1_epi16(96);
        let c64 = _mm256_set1_epi16(64);
        let st = stride;
        let mut m1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src as *const __m128i));
        let mut m2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.offset(st) as *const __m128i));
        let mut m3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.offset(2 * st) as *const __m128i));
        let mut m0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.offset(-st) as *const __m128i));
        let mut s = src.offset(3 * st);
        let mut d = dst;
        for _ in 0..h {
            let m4 = _mm256_cvtepu8_epi16(_mm_loadu_si128(s as *const __m128i));
            let m0w = _mm256_mullo_epi16(m0, seven);
            let m5 = _mm256_mullo_epi16(m1, c42);
            let m6 = _mm256_mullo_epi16(m2, c96);
            let m0w = _mm256_add_epi16(m0w, m3);
            s = s.offset(st);
            let m0w = _mm256_add_epi16(m0w, m3);
            let m5 = _mm256_add_epi16(m5, m6);
            let m0w = _mm256_add_epi16(m0w, m4);
            let m5 = _mm256_subs_epu16(m5, m0w);
            let m5 = _mm256_add_epi16(m5, c64);
            let m5 = _mm256_srli_epi16(m5, 7);
            let m5 = packus16(m5);
            // SAFETY: 16 readable+writable bytes at `d`.
            op_store_avx2::<AVG>(d, m5);
            d = d.offset(st);
            m0 = m1;
            m1 = m2;
            m2 = m3;
            m3 = m4;
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    const MARGIN: usize = 6;

    /// Allocate a source and destination buffer with `MARGIN` rows/cols of
    /// slack around a block whose top-left is at `(MARGIN, MARGIN)`.
    /// Rows always cover a 16-row block so `cavs_qpel_c(size=16)` is in
    /// bounds even when `h < 16`.
    fn alloc(h: usize, w: usize, stride: usize, seed: u32) -> (Vec<u8>, Vec<u8>, usize, usize) {
        let rows = h.max(16) + 2 * MARGIN;
        let len = rows * stride + w + 2 * MARGIN;
        let src = pattern(len, seed);
        let dst = vec![0x5Au8; len];
        let off = MARGIN * stride + MARGIN;
        (src, dst, off, off)
    }

    const STRIDES: [usize; 7] = [8, 9, 16, 17, 31, 32, 33];
    const HS: [usize; 12] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31];

    #[test]
    fn scalar_kernels_match_c_reference() {
        for &stride in &STRIDES {
            for &h in &HS {
                let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x1234_5678);
                for &avg in &[false, true] {
                    let mut d2 = d1.clone();
                    cavs_qpel8_h_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                    cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 2);
                    for y in 0..h.min(8) {
                        assert_eq!(
                            &d1[doff + y * stride..doff + y * stride + 8],
                            &d2[doff + y * stride..doff + y * stride + 8],
                            "h stride={stride} h={h} avg={avg} y={y}"
                        );
                    }

                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x2345_6789);
                    let mut d2 = d1.clone();
                    cavs_qpel8_v2_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                    cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 8);
                    for y in 0..h.min(8) {
                        assert_eq!(
                            &d1[doff + y * stride..doff + y * stride + 8],
                            &d2[doff + y * stride..doff + y * stride + 8],
                            "v2 stride={stride} h={h} avg={avg} y={y}"
                        );
                    }

                    let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x3456_789A);
                    let mut d2 = d1.clone();
                    cavs_qpel8_v3_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                    cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 12);
                    for y in 0..h.min(8) {
                        assert_eq!(
                            &d1[doff + y * stride..doff + y * stride + 8],
                            &d2[doff + y * stride..doff + y * stride + 8],
                            "v3 stride={stride} h={h} avg={avg} y={y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sse2_kernels_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            for &stride in &STRIDES {
                for &h in &HS {
                    for &avg in &[false, true] {
                        // horizontal
                        let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0xDEAD_BEEF);
                        let mut d2 = d1.clone();
                        cavs_qpel8_h_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                        // SAFETY: SSE2 available; buffers carry MARGIN rows/cols.
                        unsafe {
                            if avg {
                                cavs_qpel8_h_sse2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel8_h_sse2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        assert_eq!(d1, d2, "sse2 h stride={stride} h={h} avg={avg}");

                        // vertical hpel
                        let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0xCAFE_BABE);
                        let mut d2 = d1.clone();
                        cavs_qpel8_v2_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                        // SAFETY: as above.
                        unsafe {
                            if avg {
                                cavs_qpel8_v2_sse2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel8_v2_sse2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        assert_eq!(d1, d2, "sse2 v2 stride={stride} h={h} avg={avg}");

                        // vertical qpel_r
                        let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x0BAD_F00D);
                        let mut d2 = d1.clone();
                        cavs_qpel8_v3_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                        // SAFETY: as above.
                        unsafe {
                            if avg {
                                cavs_qpel8_v3_sse2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel8_v3_sse2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        assert_eq!(d1, d2, "sse2 v3 stride={stride} h={h} avg={avg}");

                        // mc01 = v3 with negative stride
                        let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0x1111_2222);
                        let mut d2 = d1.clone();
                        cavs_qpel8_mc01_scalar(&mut d1, doff, &src, soff, stride, avg);
                        // SAFETY: as above; negative-stride v3 reads rows
                        // -1..=9 and writes rows 0..7.
                        unsafe {
                            if avg {
                                cavs_qpel8_v3_sse2::<true>(
                                    d2.as_mut_ptr().add(doff + 7 * stride),
                                    src.as_ptr().add(soff + 8 * stride),
                                    -(stride as isize),
                                    8,
                                );
                            } else {
                                cavs_qpel8_v3_sse2::<false>(
                                    d2.as_mut_ptr().add(doff + 7 * stride),
                                    src.as_ptr().add(soff + 8 * stride),
                                    -(stride as isize),
                                    8,
                                );
                            }
                        }
                        assert_eq!(d1, d2, "sse2 mc01 stride={stride} avg={avg}");
                    }
                }
            }
        }
    }

    #[test]
    fn sse2_kernels_unaligned() {
        #[cfg(target_arch = "x86_64")]
        if has_sse2() && std::is_x86_feature_detected!("sse2") {
            for &stride in &STRIDES {
                for &h in &HS {
                    for &avg in &[false, true] {
                        let (src, mut d1, soff, doff) = alloc(h, 8, stride, 0x5555_6666);
                        let mut d2 = d1.clone();
                        // Shift the block origin by one byte: every load is
                        // then unaligned.
                        let (soff, doff) = (soff + 1, doff + 1);
                        cavs_qpel8_v3_scalar(&mut d1, doff, &src, soff, stride, h, avg);
                        // SAFETY: SSE2 available; buffers carry MARGIN.
                        unsafe {
                            if avg {
                                cavs_qpel8_v3_sse2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel8_v3_sse2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        assert_eq!(d1, d2, "sse2 unaligned v3 stride={stride} h={h} avg={avg}");
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_kernels_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() && std::is_x86_feature_detected!("avx2") {
            for &stride in &[16usize, 17, 24, 31, 32, 33, 48, 64] {
                for &h in &HS {
                    for &avg in &[false, true] {
                        let (src, mut d1, soff, doff) = alloc(h, 16, stride, 0x1357_2468);
                        let mut d2 = d1.clone();
                        cavs_qpel_c(&mut d1, doff, &src, soff, stride, 16, avg, 2);
                        // SAFETY: AVX2 available; buffers carry MARGIN.
                        unsafe {
                            if avg {
                                cavs_qpel16_h_avx2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel16_h_avx2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        for y in 0..h.min(16) {
                            assert_eq!(
                                &d1[doff + y * stride..doff + y * stride + 16],
                                &d2[doff + y * stride..doff + y * stride + 16],
                                "avx2 h stride={stride} h={h} avg={avg} y={y}"
                            );
                        }

                        let (src, mut d1, soff, doff) = alloc(h, 16, stride, 0x2468_1357);
                        let mut d2 = d1.clone();
                        cavs_qpel_c(&mut d1, doff, &src, soff, stride, 16, avg, 8);
                        // SAFETY: as above.
                        unsafe {
                            if avg {
                                cavs_qpel16_v2_avx2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel16_v2_avx2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        for y in 0..h.min(16) {
                            assert_eq!(
                                &d1[doff + y * stride..doff + y * stride + 16],
                                &d2[doff + y * stride..doff + y * stride + 16],
                                "avx2 v2 stride={stride} h={h} avg={avg} y={y}"
                            );
                        }

                        let (src, mut d1, soff, doff) = alloc(h, 16, stride, 0x3579_1468);
                        let mut d2 = d1.clone();
                        cavs_qpel_c(&mut d1, doff, &src, soff, stride, 16, avg, 12);
                        // SAFETY: as above.
                        unsafe {
                            if avg {
                                cavs_qpel16_v3_avx2::<true>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            } else {
                                cavs_qpel16_v3_avx2::<false>(
                                    d2.as_mut_ptr().add(doff),
                                    src.as_ptr().add(soff),
                                    stride as isize,
                                    h,
                                );
                            }
                        }
                        for y in 0..h.min(16) {
                            assert_eq!(
                                &d1[doff + y * stride..doff + y * stride + 16],
                                &d2[doff + y * stride..doff + y * stride + 16],
                                "avx2 v3 stride={stride} h={h} avg={avg} y={y}"
                            );
                        }

                        // mc01_16 = v3_16 with negative stride
                        let (src, mut d1, soff, doff) = alloc(16, 16, stride, 0x4680_2579);
                        let mut d2 = d1.clone();
                        cavs_qpel_c(&mut d1, doff, &src, soff, stride, 16, avg, 4);
                        // SAFETY: as above; negative-stride v3 reads rows
                        // -1..=17 and writes rows 0..15.
                        unsafe {
                            if avg {
                                cavs_qpel16_v3_avx2::<true>(
                                    d2.as_mut_ptr().add(doff + 15 * stride),
                                    src.as_ptr().add(soff + 16 * stride),
                                    -(stride as isize),
                                    16,
                                );
                            } else {
                                cavs_qpel16_v3_avx2::<false>(
                                    d2.as_mut_ptr().add(doff + 15 * stride),
                                    src.as_ptr().add(soff + 16 * stride),
                                    -(stride as isize),
                                    16,
                                );
                            }
                        }
                        assert_eq!(d1, d2, "avx2 mc01 stride={stride} avg={avg}");
                    }
                }
            }
        }
    }

    #[test]
    fn dispatch_matches_scalar_all_modes() {
        for &stride in &[8usize, 16, 24, 32, 33] {
            for &size in &[8usize, 16] {
                for mode in 0..16usize {
                    for &avg in &[false, true] {
                        let (src, mut d1, soff, doff) =
                            alloc(size, size, stride, 0xFACE_1234 ^ mode as u32);
                        let mut d2 = d1.clone();
                        cavs_qpel_c(&mut d1, doff, &src, soff, stride, size, avg, mode);
                        cavs_qpel(&mut d2, doff, &src, soff, stride, size, avg, mode);
                        assert_eq!(
                            d1, d2,
                            "dispatch size={size} mode={mode} avg={avg} stride={stride}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scalar_c_cross_check_kernels() {
        // cavs_qpel_c must agree with the dedicated scalar kernels for the
        // four SIMD modes (guards against table/kernel divergence).
        for &stride in &[8usize, 16, 32] {
            for &avg in &[false, true] {
                let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0xABCD_1234);
                let mut d2 = d1.clone();
                cavs_qpel8_h_scalar(&mut d1, doff, &src, soff, stride, 8, avg);
                cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 2);
                assert_eq!(d1, d2, "c vs kernel h avg={avg}");

                let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0xABCD_5678);
                let mut d2 = d1.clone();
                cavs_qpel8_v2_scalar(&mut d1, doff, &src, soff, stride, 8, avg);
                cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 8);
                assert_eq!(d1, d2, "c vs kernel v2 avg={avg}");

                let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0xABCD_9ABC);
                let mut d2 = d1.clone();
                cavs_qpel8_v3_scalar(&mut d1, doff, &src, soff, stride, 8, avg);
                cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 12);
                assert_eq!(d1, d2, "c vs kernel v3 avg={avg}");

                let (src, mut d1, soff, doff) = alloc(8, 8, stride, 0xABCD_DEF0);
                let mut d2 = d1.clone();
                cavs_qpel8_mc01_scalar(&mut d1, doff, &src, soff, stride, avg);
                cavs_qpel_c(&mut d2, doff, &src, soff, stride, 8, avg, 4);
                assert_eq!(d1, d2, "c vs kernel mc01 avg={avg}");
            }
        }
    }
}
