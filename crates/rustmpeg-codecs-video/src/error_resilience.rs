//! `libavcodec/error_resilience.c` â€” error resilience / concealment.
//!
//! Clean-room, bit-exact Rust port of FFmpeg release/9.1
//! `libavcodec/error_resilience.c` (the full concealment engine).  The two
//! small entry points that `mpeg_er.c` itself uses (`ff_er_init`,
//! `ff_er_frame_start`) are ported in [`crate::mpeg_er`] together with the
//! `mpeg_er.c` glue; this module ports everything else:
//!
//! * `set_mv_strides`, `put_dc`, `filter181`, `guess_dc`, `h_block_filter`,
//!   `v_block_filter`, `add_blocklist`, `guess_mv`, `is_intra_more_likely`,
//!   `er_supported` (all `static` in C, exposed here for oracle testing).
//! * [`ff_er_add_slice`] â€” public upstream entry point.
//! * [`ff_er_frame_end`] / [`ff_er_frame_end_ctx`] â€” public upstream entry
//!   point (`void ff_er_frame_end(ERContext *s, int *decode_error_flags)`).
//!
//! # Which `ERContext`?
//!
//! The crate has two `ERContext` models (see `mpegvideo.rs` and `mpeg_er.rs`).
//! This port targets [`crate::mpeg_er::ERContext`]: it is the only model that
//! owns complete storage for every field the engine touches
//! (`motion_val`/`ref_index`/`mb_type` as `Rc<Vec<..>>`, `dc_val` with its
//! base allocation, `cur_pic.f: Option<AVFrame>`), it is the context wired
//! into the crate's `MpegEncContext` (`MpegEncContext::er`), and
//! `mpeg_er.rs` already ports `ff_er_init`/`ff_er_frame_start` against it.
//!
//! # Safe-Rust mapping notes / documented limits
//!
//! * The crate is `#![forbid(unsafe_code)]`.  Every C pointer walk is
//!   expressed with owned `Vec` planes, byte offsets and slices.
//! * **Pixel authority.**  C reads/writes `s->cur_pic.f->data[p]` /
//!   `linesize[p]`; the *same* buffers are what `decode_mb` (i.e.
//!   `mpeg_er_decode_mb` â†’ `ff_mpv_reconstruct_mb`) reconstructs into.  In the
//!   crate those buffers are the `MpegEncContext` work-picture planes
//!   (`mpv.cur_pic.data[p]` / `mpv.cur_pic.linesize[p]`), so the port maps
//!   `s->cur_pic.f->data[p]` â†’ `mpv.cur_pic.data[p]` and
//!   `s->cur_pic.f->linesize[p]` â†’ `mpv.cur_pic.linesize[p]`.  The
//!   `ERContext`'s own `cur_pic.f: Option<AVFrame>` snapshot is used for the
//!   frame *metadata* (`width`/`height`/`format`/`pict_type`/
//!   `decode_error_flags`) and the `NULL`-presence tests, exactly where C
//!   reads `s->cur_pic.f->â€¦`.  `last_pic`/`next_pic` follow the same rule.
//!   The result is that concealment writes land in the real frame and the
//!   `guess_mv` scoring loop reads the pixels `decode_mb` just produced â€”
//!   bit-identical to C.
//! * **`decode_mb` opaque / borrow splitting.**  C calls
//!   `s->decode_mb(s->opaque, â€¦)` where `opaque` is the *owning*
//!   `MpegEncContext` (`s == &mpv->er`).  Safe Rust cannot hold `&mut mpv.er`
//!   and `&mut mpv` at once, so the integrated entry point
//!   [`ff_er_frame_end`] takes `&mut MpegEncContext` and `std::mem::take`s the
//!   `er` field out (the engine then owns an independent `ERContext` while
//!   `decode_mb` receives `&mut MpegEncContext`), restoring it afterwards.
//!   [`ff_er_frame_end_ctx`] is the low-level entry for callers that already
//!   hold a standalone `ERContext`.  `decode_mb` must not read `mpv.er`
//!   (true for `mpeg_er_decode_mb`).
//! * **`Rc` table copy-on-write.**  `ERContext::{cur_pic,last_pic,next_pic}.
//!   {mb_type,motion_val,ref_index}` and `mbskip_table`/`mbintra_table` are
//!   `Rc<Vec<..>>` clones of the work-picture tables (C shares one allocation).
//!   The port mutates them through `Rc::make_mut`; the mutations are therefore
//!   visible on the `ERContext` (the C-faithful location) but are **not**
//!   propagated back into the `MpegEncContext` work-picture tables (a
//!   documented limit of the crate's shared-`Rc` model).  Concealment pixel
//!   output is unaffected: `decode_mb` receives the guessed MVs through
//!   `&s.mv`, not through the tables.
//! * **`guess_mv` scratch.**  C packs `blocklist`/`next_blocklist`/`fixed`
//!   into `s->er_temp_buffer` as raw bytes.  Safe Rust cannot reinterpret the
//!   byte buffer as `[[i32;2]]` without `unsafe`, so the port uses local
//!   typed `Vec`s (`Vec<[i32;2]>`, `Vec<u8>`) of the same sizes.  The scratch
//!   is never read outside `guess_mv`, so this is observably identical.
//! * **Threading.**  `ff_thread_await_progress` / `ff_thread_progress_await`
//!   are no-ops (single-threaded port, `HAVE_THREADS == 0`);
//!   `atomic_int error_count` is a plain `i32` with `wrapping_add` /
//!   `i32::MAX` stores matching the C atomics.
//! * **`err_recognition`.**  The crate's `mpeg_er::Avctx` subset does not model
//!   `err_recognition`, so the `AV_EF_EXPLODE` ("handle missing slices") branch
//!   of `ff_er_frame_end` is dead code and is ported as an `if false`-style
//!   guard (documented limit).
//! * **`s.avctx` is a snapshot.**  `ff_mpeg_er_init` clones `mpv.avctx` into
//!   `er.avctx`; callers must keep the two in sync (the crate's `mpeg_er`
//!   oracle tests do this explicitly).
//! * **`av_log` / `av_assert`.**  Logging is a no-op (the crate has no logger
//!   on this path); `av_assert0/1/2` become `debug_assert!` (C guarantees the
//!   conditions; the port keeps them as debug-only checks).  The
//!   `guess_dc` OOM `goto fail` path is unreachable (Rust allocation aborts).
//! * **`FF_DECODE_ERROR_CONCEALMENT_ACTIVE`** (`libavutil/frame.h`) is `4`; it
//!   is not yet defined by `rustmpeg-util`, so it is defined locally.
//! * **`ff_crop_tab`.**  C indexes `ff_crop_tab + MAX_NEG_CROP`; the table is a
//!   clamp-to-`[0,255]` lookup, reproduced by [`crop_tab`].
//!
//! # Traps (upstream quirks reproduced bit-exactly)
//!
//! * `filter181` clips to `[INT_MIN/10923, INT_MAX/10923 - 32768]` *before*
//!   the `* 10923 + 32768) >> 16` fixed-point round â€” the clip bounds are
//!   computed with C truncation (`i32::MIN / 10923 == -196602`).
//! * `h_block_filter`/`v_block_filter` test
//!   `FFABS(mv[0] - mv2[0]) + FFABS(mv[1] + mv2[1]) < 2` â€” note the **plus**
//!   on the second component (upstream quirk, reproduced).
//! * `guess_mv` mean/median: the `goto skip_mean_and_median` fires when any
//!   neighbour `ref` differs from the previous one; the median uses
//!   `sum - max - min` and is halved only when `pred_count == 4`; the zero-MV
//!   and last-MV predictors are always appended; scoring uses `<=` so the
//!   **last** predictor wins ties.
//! * `guess_mv`'s blocklist pass loop is `for (pass = 0; (changed || pass < 2)
//!   && pass < 10; pass++)` and the parity skip is `(mb_x ^ mb_y ^ pass) & 1`.
//! * `put_dc` clamps DC to `[0, 2040]` and writes `dc / 8` (C truncation).
//! * `ff_er_frame_end`'s "handle overlapping slices" backward pass sets
//!   `end_ok` on `error & (1 << error_type)` **or** `error & (8 << error_type)`.
//! * The `memset(&s->cur_pic, 0, â€¦)` at the end of `ff_er_frame_end` resets the
//!   `ERPicture` structs; in the crate this drops the owned `AVFrame`
//!   snapshot (a C pointer would keep the heap frame alive).

// A literal C port intentionally uses C-style shadowing, sign-lossy casts and
// wide function-pointer types; silence the pedantic lints that would
// otherwise fire on every function (same policy as `mpeg_er.rs`).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::shadow_unrelated,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::must_use_candidate,
    clippy::doc_markdown,
    clippy::assign_op_pattern,
    clippy::clone_on_copy,
    clippy::collapsible_if,
    clippy::collapsible_match,
    clippy::nonminimal_bool,
    clippy::bool_assert_comparison,
    clippy::needless_late_init,
    clippy::deref_by_slicing,
    clippy::decimal_literal_representation,
    clippy::unused_self,
    clippy::redundant_closure_for_method_calls
)]

use rustmpeg_codec_core::avcodec::{
    AV_EF_EXPLODE, FF_DEBUG_ER, FF_EC_DEBLOCK, FF_EC_FAVOR_INTER, FF_EC_GUESS_MVS, FF_THREAD_SLICE,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_MPEG2VIDEO};
use rustmpeg_codec_core::mpegutils::{
    is_8x8, is_inter, is_intra, MB_TYPE_16X16, MB_TYPE_FORWARD_MV, MB_TYPE_INTRA4x4, MB_TYPE_L0,
};
use rustmpeg_util::char::av_clip;

use crate::mpeg_er::{
    ERContext, ERPicture, MpegEncContext, MPV_MAX_PLANES, MV_DIR_BACKWARD, MV_DIR_FORWARD,
    MV_TYPE_16X16, MV_TYPE_8X8, AV_PICTURE_TYPE_B, AV_PICTURE_TYPE_I, ER_AC_END, ER_AC_ERROR,
    ER_DC_END, ER_DC_ERROR, ER_MB_END, ER_MB_ERROR, ER_MV_END, ER_MV_ERROR, VP_START,
};

// Re-export the two entry points that live in `mpeg_er.rs` so this module is a
// complete port of `libavcodec/error_resilience.c`.
pub use crate::mpeg_er::{ff_er_frame_start, ff_er_init};

// ============================================================================
// Constants â€” libavcodec/error_resilience.h / mpegvideo.h / libavutil/frame.h
// ============================================================================

/// `MV_FROZEN` (guess_mv fixed[] flags).
pub const MV_FROZEN: u8 = 8;
/// `MV_CHANGED`.
pub const MV_CHANGED: u8 = 4;
/// `MV_UNCHANGED`.
pub const MV_UNCHANGED: u8 = 2;
/// `MV_LISTED`.
pub const MV_LISTED: u8 = 1;

/// `FF_DECODE_ERROR_CONCEALMENT_ACTIVE` (libavutil/frame.h).
pub const FF_DECODE_ERROR_CONCEALMENT_ACTIVE: i32 = 4;

/// `MAX_NEG_CROP` (mathops.h) â€” the offset of the usable `ff_crop_tab` window.
const MAX_NEG_CROP: i32 = 1024;

/// `ff_crop_tab[MAX_NEG_CROP + x]` â€” clamp `x` to `[0, 255]`.
///
/// The upstream table is `1024` zero bytes, then `0..=255`, then `1024` bytes
/// of `255`; indexing it at `MAX_NEG_CROP + x` is exactly a saturating clamp.
#[inline]
fn crop_tab(x: i32) -> u8 {
    if x < 0 {
        0
    } else if x > 255 {
        255
    } else {
        x as u8
    }
}

/// `FFMAX(a, b)` for `i32`.
#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// `FFMIN(a, b)` for `i32`.
#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

/// `FFABS(a)` for `i32` (C `abs`; ER values never hit `i32::MIN`).
#[inline]
fn ffabs(a: i32) -> i32 {
    a.abs()
}

/// Read `s->cur_pic.f` presence (C `s->cur_pic.f != NULL`).
#[inline]
fn er_pic_present(p: &ERPicture) -> bool {
    p.f.is_some()
}

/// Read `s->X_pic.f->data[0] != NULL` (C presence of the luma plane).
#[inline]
fn er_pic_data0_present(p: &ERPicture) -> bool {
    p.f.as_ref().is_some_and(|f| f.buf[0].is_some())
}

// ============================================================================
// libavcodec/error_resilience.c â€” set_mv_strides
// ============================================================================

/// `static void set_mv_strides(ERContext *s, ptrdiff_t *mv_step,
/// ptrdiff_t *stride)`.
///
/// `*stride` is the number of MVs to get to the next row, `*mv_step` the
/// number of MVs per row or column in a macroblock.
pub fn set_mv_strides(s: &ERContext, mv_step: &mut isize, stride: &mut isize) {
    if s.avctx.codec_id == AV_CODEC_ID_H264 {
        debug_assert_ne!(s.quarter_sample, 0, "av_assert0(s->quarter_sample)");
        *mv_step = 4;
        *stride = s.mb_width.wrapping_mul(4) as isize;
    } else {
        *mv_step = 2;
        *stride = s.b8_stride;
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” put_dc
// ============================================================================

/// `static void put_dc(ERContext *s, uint8_t *dest_y, uint8_t *dest_cb,
/// uint8_t *dest_cr, int mb_x, int mb_y)`.
///
/// Replace the current MB with a flat DC-only version.  The destination
/// pointers are the `MpegEncContext` work-picture planes (see module docs).
pub fn put_dc(s: &mut ERContext, mpv: &mut MpegEncContext, mb_x: i32, mb_y: i32) {
    let linesize = mpv.cur_pic.linesize;
    let ls0 = linesize[0];
    let ls1 = linesize[1];
    let ls2 = linesize[2];
    let b8_stride = s.b8_stride;
    let mb_stride = s.mb_stride;
    let dc_off0 = s.dc_val.off[0];
    let dc_off1 = s.dc_val.off[1];
    let dc_off2 = s.dc_val.off[2];

    // dest_y = s->cur_pic.f->data[0] + mb_x * 16 + mb_y * 16 * linesize[0]
    let dest_y = (mb_y as isize * 16 * ls0 + mb_x as isize * 16) as usize;

    let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
    for i in 0..4 {
        // dc = s->dc_val[0][mb_x * 2 + (i & 1) + (mb_y * 2 + (i >> 1)) * s->b8_stride]
        let idx = dc_off0
            + (mb_x.wrapping_mul(2).wrapping_add(i & 1) as isize
                + (mb_y.wrapping_mul(2).wrapping_add(i >> 1) as isize * b8_stride))
                as usize;
        let mut dc = base[idx] as i32;
        if dc < 0 {
            dc = 0;
        } else if dc > 2040 {
            dc = 2040;
        }
        let val = (dc / 8) as u8;
        for y in 0..8 {
            for x in 0..8 {
                let p = dest_y
                    + x as usize
                    + (i & 1) as usize * 8
                    + (y as usize + (i >> 1) as usize * 8) * ls0 as usize;
                mpv.cur_pic.data[0][p] = val;
            }
        }
    }

    // dcu = s->dc_val[1][mb_x + mb_y * s->mb_stride]
    let dcu_idx = dc_off1 + (mb_x as isize + mb_y as isize * mb_stride) as usize;
    let dcv_idx = dc_off2 + (mb_x as isize + mb_y as isize * mb_stride) as usize;
    let mut dcu = base[dcu_idx] as i32;
    let mut dcv = base[dcv_idx] as i32;
    if dcu < 0 {
        dcu = 0;
    } else if dcu > 2040 {
        dcu = 2040;
    }
    if dcv < 0 {
        dcv = 0;
    } else if dcv > 2040 {
        dcv = 2040;
    }

    // if (dest_cr) â€” chroma present
    if !mpv.cur_pic.data[2].is_empty() {
        let dest_cb = (mb_y as isize * 8 * ls1 + mb_x as isize * 8) as usize;
        let dest_cr = (mb_y as isize * 8 * ls2 + mb_x as isize * 8) as usize;
        for y in 0..8 {
            for x in 0..8 {
                mpv.cur_pic.data[1][dest_cb + x as usize + y as usize * ls1 as usize] = (dcu / 8) as u8;
                mpv.cur_pic.data[2][dest_cr + x as usize + y as usize * ls2 as usize] = (dcv / 8) as u8;
            }
        }
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” filter181
// ============================================================================

/// `static void filter181(int16_t *data, int width, int height,
/// ptrdiff_t stride)`.
///
/// The 181 tap DC filter (a.k.a. the "1 8 1" filter) used to smooth the
/// guessed luma DC values.
pub fn filter181(data: &mut [i16], width: i32, height: i32, stride: isize) {
    // horizontal filter
    for y in 1..height - 1 {
        let mut prev_dc = data[(y as isize * stride) as usize] as i32;
        for x in 1..width - 1 {
            let p = (x as isize + y as isize * stride) as usize;
            // dc = -prev_dc + data[x + y*stride] * 8 - data[x + 1 + y*stride]
            let dc = -prev_dc
                + data[p] as i32 * 8
                - data[(x as isize + 1 + y as isize * stride) as usize] as i32;
            // dc = (av_clip(dc, INT_MIN/10923, INT_MAX/10923 - 32768) * 10923 + 32768) >> 16
            let dc = (av_clip(
                dc,
                i32::MIN / 10923,
                i32::MAX / 10923 - 32768,
            )
            .wrapping_mul(10923)
            .wrapping_add(32768))
                >> 16;
            prev_dc = data[p] as i32;
            data[p] = dc as i16;
        }
    }

    // vertical filter
    for x in 1..width - 1 {
        let mut prev_dc = data[x as usize] as i32;
        for y in 1..height - 1 {
            let p = (x as isize + y as isize * stride) as usize;
            let dc = -prev_dc
                + data[p] as i32 * 8
                - data[(x as isize + (y as isize + 1) * stride) as usize] as i32;
            let dc = (av_clip(
                dc,
                i32::MIN / 10923,
                i32::MAX / 10923 - 32768,
            )
            .wrapping_mul(10923)
            .wrapping_add(32768))
                >> 16;
            prev_dc = data[p] as i32;
            data[p] = dc as i16;
        }
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” guess_dc
// ============================================================================

/// `static void guess_dc(ERContext *s, int16_t *dc, int w, int h,
/// ptrdiff_t stride, int is_luma)`.
///
/// Guess the DC of blocks which do not have an undamaged DC, by weighted
/// averaging of the nearest undamaged DC in each of the four directions.
///
/// `dc` is the plane's DC slice (`&mut base[off..]`); `mb_type` /
/// `error_status_table` / `mb_stride` are the `ERContext` fields the C code
/// reads through `s`.
#[allow(clippy::too_many_arguments)]
pub fn guess_dc(
    error_status_table: &[u8],
    mb_type: &[u32],
    mb_stride: isize,
    dc: &mut [i16],
    w: i32,
    h: i32,
    stride: isize,
    is_luma: i32,
) {
    let n = stride.wrapping_mul(h as isize) as usize;
    // C: int16_t (*col)[4] = av_malloc_array(stride, h*sizeof(int16_t)*4);
    //    uint32_t (*dist)[4] = av_malloc_array(stride, h*sizeof(uint32_t)*4);
    // (the OOM goto fail is unreachable: Rust allocation aborts)
    let mut col = vec![[0i16; 4]; n];
    let mut dist = vec![[0u32; 4]; n];

    for b_y in 0..h {
        let mut color: i32 = 1024;
        let mut distance: i32 = -1;
        for b_x in 0..w {
            let mb_index_j = (b_x >> is_luma) + (b_y >> is_luma) * mb_stride as i32;
            let error_j = error_status_table[mb_index_j as usize];
            let intra_j = is_intra(mb_type[mb_index_j as usize]);
            if intra_j == false || ((error_j as u32) & ER_DC_ERROR) == 0 {
                color = dc[(b_x as isize + b_y as isize * stride) as usize] as i32;
                distance = b_x;
            }
            let idx = (b_x as isize + b_y as isize * stride) as usize;
            col[idx][1] = color as i16;
            dist[idx][1] = if distance >= 0 {
                (b_x - distance) as u32
            } else {
                9999
            };
        }
        color = 1024;
        distance = -1;
        for b_x in (0..w).rev() {
            let mb_index_j = (b_x >> is_luma) + (b_y >> is_luma) * mb_stride as i32;
            let error_j = error_status_table[mb_index_j as usize];
            let intra_j = is_intra(mb_type[mb_index_j as usize]);
            if intra_j == false || ((error_j as u32) & ER_DC_ERROR) == 0 {
                color = dc[(b_x as isize + b_y as isize * stride) as usize] as i32;
                distance = b_x;
            }
            let idx = (b_x as isize + b_y as isize * stride) as usize;
            col[idx][0] = color as i16;
            dist[idx][0] = if distance >= 0 {
                (distance - b_x) as u32
            } else {
                9999
            };
        }
    }
    for b_x in 0..w {
        let mut color: i32 = 1024;
        let mut distance: i32 = -1;
        for b_y in 0..h {
            let mb_index_j = (b_x >> is_luma) + (b_y >> is_luma) * mb_stride as i32;
            let error_j = error_status_table[mb_index_j as usize];
            let intra_j = is_intra(mb_type[mb_index_j as usize]);
            if intra_j == false || ((error_j as u32) & ER_DC_ERROR) == 0 {
                color = dc[(b_x as isize + b_y as isize * stride) as usize] as i32;
                distance = b_y;
            }
            let idx = (b_x as isize + b_y as isize * stride) as usize;
            col[idx][3] = color as i16;
            dist[idx][3] = if distance >= 0 {
                (b_y - distance) as u32
            } else {
                9999
            };
        }
        color = 1024;
        distance = -1;
        for b_y in (0..h).rev() {
            let mb_index_j = (b_x >> is_luma) + (b_y >> is_luma) * mb_stride as i32;
            let error_j = error_status_table[mb_index_j as usize];
            let intra_j = is_intra(mb_type[mb_index_j as usize]);
            if intra_j == false || ((error_j as u32) & ER_DC_ERROR) == 0 {
                color = dc[(b_x as isize + b_y as isize * stride) as usize] as i32;
                distance = b_y;
            }
            let idx = (b_x as isize + b_y as isize * stride) as usize;
            col[idx][2] = color as i16;
            dist[idx][2] = if distance >= 0 {
                (distance - b_y) as u32
            } else {
                9999
            };
        }
    }

    for b_y in 0..h {
        for b_x in 0..w {
            let mb_index = (b_x >> is_luma) + (b_y >> is_luma) * mb_stride as i32;
            let error = error_status_table[mb_index as usize];

            if is_inter(mb_type[mb_index as usize]) {
                continue; // inter
            }
            if (error as u32) & ER_DC_ERROR == 0 {
                continue; // dc-ok
            }

            let idx = (b_x as isize + b_y as isize * stride) as usize;
            let mut weight_sum: i64 = 0;
            let mut guess: i64 = 0;
            for j in 0..4 {
                // int64_t weight = 256 * 256 * 256 * 16 / FFMAX(dist[...][j], 1);
                let weight = 256i64 * 256 * 256 * 16 / ffmax(dist[idx][j] as i32, 1) as i64;
                guess += weight * col[idx][j] as i64;
                weight_sum += weight;
            }
            guess = (guess + weight_sum / 2) / weight_sum;
            dc[idx] = guess as i16;
        }
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” h_block_filter / v_block_filter
// ============================================================================

/// `static void h_block_filter(ERContext *s, uint8_t *dst, int w, int h,
/// ptrdiff_t stride, int is_luma)`.
///
/// Simple horizontal deblocking filter used for error resilience.
pub fn h_block_filter(
    s: &mut ERContext,
    dst: &mut [u8],
    w: i32,
    h: i32,
    stride: isize,
    is_luma: i32,
) {
    let mut mvx_stride: isize = 0;
    let mut mvy_stride: isize = 0;
    set_mv_strides(s, &mut mvx_stride, &mut mvy_stride);
    mvx_stride >>= is_luma;
    mvy_stride *= mvx_stride;

    let mb_stride = s.mb_stride;
    let mb_width = s.mb_width;
    let mb_height = s.mb_height;
    let _ = (mb_width, mb_height);

    for b_y in 0..h {
        for b_x in 0..w - 1 {
            let left_status = s.error_status_table
                [(b_x >> is_luma) as usize + (b_y >> is_luma) as usize * mb_stride as usize];
            let right_status = s.error_status_table
                [((b_x + 1) >> is_luma) as usize + (b_y >> is_luma) as usize * mb_stride as usize];
            let left_intra = is_intra(
                s.cur_pic.mb_type[(b_x >> is_luma) as usize
                    + (b_y >> is_luma) as usize * mb_stride as usize],
            );
            let right_intra = is_intra(
                s.cur_pic.mb_type[((b_x + 1) >> is_luma) as usize
                    + (b_y >> is_luma) as usize * mb_stride as usize],
            );
            let left_damage = (left_status as u32) & ER_MB_ERROR != 0;
            let right_damage = (right_status as u32) & ER_MB_ERROR != 0;
            let offset = b_x as isize * 8 + b_y as isize * stride * 8;
            let left_mv = s.cur_pic.motion_val[0]
                [(mvy_stride * b_y as isize + mvx_stride * b_x as isize) as usize];
            let right_mv = s.cur_pic.motion_val[0]
                [(mvy_stride * b_y as isize + mvx_stride * (b_x + 1) as isize) as usize];
            if !(left_damage || right_damage) {
                continue; // both undamaged
            }
            if !left_intra
                && !right_intra
                && ffabs(left_mv[0] as i32 - right_mv[0] as i32)
                    + ffabs(left_mv[1] as i32 + right_mv[1] as i32)
                    < 2
            {
                continue;
            }

            for y in 0..8 {
                let p7 = (offset + 7 + y as isize * stride) as usize;
                let p6 = (offset + 6 + y as isize * stride) as usize;
                let p8 = (offset + 8 + y as isize * stride) as usize;
                let p9 = (offset + 9 + y as isize * stride) as usize;
                let p5 = (offset + 5 + y as isize * stride) as usize;
                let p4 = (offset + 4 + y as isize * stride) as usize;
                let p10 = (offset + 10 + y as isize * stride) as usize;
                let p11 = (offset + 11 + y as isize * stride) as usize;

                let a = dst[p7] as i32 - dst[p6] as i32;
                let b = dst[p8] as i32 - dst[p7] as i32;
                let c = dst[p9] as i32 - dst[p8] as i32;

                let mut d = ffabs(b) - ((ffabs(a) + ffabs(c) + 1) >> 1);
                d = ffmax(d, 0);
                if b < 0 {
                    d = -d;
                }

                if d == 0 {
                    continue;
                }

                if !(left_damage && right_damage) {
                    d = d * 16 / 9;
                }

                if left_damage {
                    dst[p7] = crop_tab(dst[p7] as i32 + ((d * 7) >> 4));
                    dst[p6] = crop_tab(dst[p6] as i32 + ((d * 5) >> 4));
                    dst[p5] = crop_tab(dst[p5] as i32 + ((d * 3) >> 4));
                    dst[p4] = crop_tab(dst[p4] as i32 + ((d * 1) >> 4));
                }
                if right_damage {
                    dst[p8] = crop_tab(dst[p8] as i32 - ((d * 7) >> 4));
                    dst[p9] = crop_tab(dst[p9] as i32 - ((d * 5) >> 4));
                    dst[p10] = crop_tab(dst[p10] as i32 - ((d * 3) >> 4));
                    dst[p11] = crop_tab(dst[p11] as i32 - ((d * 1) >> 4));
                }
            }
        }
    }
}

/// `static void v_block_filter(ERContext *s, uint8_t *dst, int w, int h,
/// ptrdiff_t stride, int is_luma)`.
///
/// Simple vertical deblocking filter used for error resilience.
pub fn v_block_filter(
    s: &mut ERContext,
    dst: &mut [u8],
    w: i32,
    h: i32,
    stride: isize,
    is_luma: i32,
) {
    let mut mvx_stride: isize = 0;
    let mut mvy_stride: isize = 0;
    set_mv_strides(s, &mut mvx_stride, &mut mvy_stride);
    mvx_stride >>= is_luma;
    mvy_stride *= mvx_stride;

    let mb_stride = s.mb_stride;

    for b_y in 0..h - 1 {
        for b_x in 0..w {
            let top_status = s.error_status_table
                [(b_x >> is_luma) as usize + (b_y >> is_luma) as usize * mb_stride as usize];
            let bottom_status = s.error_status_table
                [(b_x >> is_luma) as usize + ((b_y + 1) >> is_luma) as usize * mb_stride as usize];
            let top_intra = is_intra(
                s.cur_pic.mb_type[(b_x >> is_luma) as usize
                    + (b_y >> is_luma) as usize * mb_stride as usize],
            );
            let bottom_intra = is_intra(
                s.cur_pic.mb_type[(b_x >> is_luma) as usize
                    + ((b_y + 1) >> is_luma) as usize * mb_stride as usize],
            );
            let top_damage = (top_status as u32) & ER_MB_ERROR != 0;
            let bottom_damage = (bottom_status as u32) & ER_MB_ERROR != 0;
            let offset = b_x as isize * 8 + b_y as isize * stride * 8;

            let top_mv = s.cur_pic.motion_val[0]
                [(mvy_stride * b_y as isize + mvx_stride * b_x as isize) as usize];
            let bottom_mv = s.cur_pic.motion_val[0]
                [(mvy_stride * (b_y + 1) as isize + mvx_stride * b_x as isize) as usize];

            if !(top_damage || bottom_damage) {
                continue; // both undamaged
            }

            if !top_intra
                && !bottom_intra
                && ffabs(top_mv[0] as i32 - bottom_mv[0] as i32)
                    + ffabs(top_mv[1] as i32 + bottom_mv[1] as i32)
                    < 2
            {
                continue;
            }

            for x in 0..8 {
                let p7 = (offset + x as isize + 7 * stride) as usize;
                let p6 = (offset + x as isize + 6 * stride) as usize;
                let p8 = (offset + x as isize + 8 * stride) as usize;
                let p9 = (offset + x as isize + 9 * stride) as usize;
                let p5 = (offset + x as isize + 5 * stride) as usize;
                let p4 = (offset + x as isize + 4 * stride) as usize;
                let p10 = (offset + x as isize + 10 * stride) as usize;
                let p11 = (offset + x as isize + 11 * stride) as usize;

                let a = dst[p7] as i32 - dst[p6] as i32;
                let b = dst[p8] as i32 - dst[p7] as i32;
                let c = dst[p9] as i32 - dst[p8] as i32;

                let mut d = ffabs(b) - ((ffabs(a) + ffabs(c) + 1) >> 1);
                d = ffmax(d, 0);
                if b < 0 {
                    d = -d;
                }

                if d == 0 {
                    continue;
                }

                if !(top_damage && bottom_damage) {
                    d = d * 16 / 9;
                }

                if top_damage {
                    dst[p7] = crop_tab(dst[p7] as i32 + ((d * 7) >> 4));
                    dst[p6] = crop_tab(dst[p6] as i32 + ((d * 5) >> 4));
                    dst[p5] = crop_tab(dst[p5] as i32 + ((d * 3) >> 4));
                    dst[p4] = crop_tab(dst[p4] as i32 + ((d * 1) >> 4));
                }
                if bottom_damage {
                    dst[p8] = crop_tab(dst[p8] as i32 - ((d * 7) >> 4));
                    dst[p9] = crop_tab(dst[p9] as i32 - ((d * 5) >> 4));
                    dst[p10] = crop_tab(dst[p10] as i32 - ((d * 3) >> 4));
                    dst[p11] = crop_tab(dst[p11] as i32 - ((d * 1) >> 4));
                }
            }
        }
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” add_blocklist / guess_mv
// ============================================================================

/// `static av_always_inline void add_blocklist(int (*blocklist)[2],
/// int *blocklist_length, uint8_t *fixed, int mb_x, int mb_y, int mb_xy)`.
#[allow(clippy::too_many_arguments)]
pub fn add_blocklist(
    blocklist: &mut [[i32; 2]],
    blocklist_length: &mut usize,
    fixed: &mut [u8],
    mb_x: i32,
    mb_y: i32,
    mb_xy: usize,
) {
    if fixed[mb_xy] != 0 {
        return;
    }
    fixed[mb_xy] = MV_LISTED;
    blocklist[*blocklist_length][0] = mb_x;
    blocklist[*blocklist_length][1] = mb_y;
    *blocklist_length += 1;
}

/// `static void guess_mv(ERContext *s)`.
///
/// Iteratively guess the motion vectors of the damaged macroblocks.  The
/// `decode_mb` callback is driven through `mpv` (see module docs).
pub fn guess_mv(s: &mut ERContext, mpv: &mut MpegEncContext) {
    let mb_stride = s.mb_stride;
    let mb_width = s.mb_width;
    let mut mb_height = s.mb_height;

    if er_pic_data0_present(&s.last_pic) {
        mb_height = ffmin(mb_height, (s.last_pic.f.as_ref().unwrap().height + 15) >> 4);
    }
    if er_pic_data0_present(&s.next_pic) {
        mb_height = ffmin(mb_height, (s.next_pic.f.as_ref().unwrap().height + 15) >> 4);
    }

    let mb_array_size = mb_stride.wrapping_mul(s.mb_height as isize) as usize;
    // C packs these into s->er_temp_buffer; see module docs.
    let mut blocklist = vec![[0i32; 2]; mb_array_size];
    let mut next_blocklist = vec![[0i32; 2]; mb_array_size];
    let mut fixed = vec![0u8; mb_array_size];

    let mut mot_step: isize = 0;
    let mut mot_stride: isize = 0;
    set_mv_strides(s, &mut mot_step, &mut mot_stride);

    let decode_mb = s.decode_mb;

    let mut num_avail = 0i32;
    // ff_thread_await_progress / ff_thread_progress_await: no-ops (single
    // threaded port).
    if !s.last_pic.motion_val[0].is_empty() {
        // await last_pic progress (no-op)
    }
    for i in 0..mb_width.wrapping_mul(mb_height) {
        let mb_xy = s.mb_index2xy[i as usize] as usize;
        let mut f: u8 = 0;
        let error = s.error_status_table[mb_xy];

        if is_intra(s.cur_pic.mb_type[mb_xy]) {
            f = MV_FROZEN; // intra // FIXME check
        }
        if (error as u32) & ER_MV_ERROR == 0 {
            f = MV_FROZEN; // inter with undamaged MV
        }

        fixed[mb_xy] = f;
        if f == MV_FROZEN {
            num_avail += 1;
        } else if er_pic_data0_present(&s.last_pic) && !s.last_pic.motion_val[0].is_empty() {
            let mb_y = (mb_xy as isize / mb_stride) as i32;
            let mb_x = (mb_xy as isize % mb_stride) as i32;
            let mot_index = (mb_x as isize + mb_y as isize * mot_stride) * mot_step;
            let last_mv = s.last_pic.motion_val[0][mot_index as usize];
            {
                let mv = std::rc::Rc::make_mut(&mut s.cur_pic.motion_val[0]);
                mv[mot_index as usize][0] = last_mv[0];
                mv[mot_index as usize][1] = last_mv[1];
            }
            {
                let ri = std::rc::Rc::make_mut(&mut s.cur_pic.ref_index[0]);
                ri[4 * mb_xy] = s.last_pic.ref_index[0][4 * mb_xy];
            }
        }
    }

    if (s.avctx.error_concealment & FF_EC_GUESS_MVS) == 0
        || num_avail <= ffmax(mb_width, mb_height) / 2
    {
        for mb_y in 0..mb_height {
            for mb_x in 0..s.mb_width {
                let mb_xy = (mb_x as isize + mb_y as isize * s.mb_stride) as usize;
                let mv_dir = if er_pic_present(&s.last_pic) && er_pic_data0_present(&s.last_pic) {
                    MV_DIR_FORWARD
                } else {
                    MV_DIR_BACKWARD
                };

                if is_intra(s.cur_pic.mb_type[mb_xy]) {
                    continue;
                }
                if (s.error_status_table[mb_xy] as u32) & ER_MV_ERROR == 0 {
                    continue;
                }

                s.mv[0][0][0] = 0;
                s.mv[0][0][1] = 0;
                if let Some(decode_mb) = decode_mb {
                    decode_mb(mpv, 0, mv_dir, MV_TYPE_16X16, &s.mv, mb_x, mb_y, 0, 0);
                }
            }
        }
        return;
    }

    let mut blocklist_length: usize = 0;
    for mb_y in 0..mb_height {
        for mb_x in 0..mb_width {
            let mb_xy = (mb_x as isize + mb_y as isize * mb_stride) as usize;
            if fixed[mb_xy] == MV_FROZEN {
                if mb_x != 0 {
                    add_blocklist(&mut blocklist, &mut blocklist_length, &mut fixed, mb_x - 1, mb_y, (mb_xy as isize - 1) as usize);
                }
                if mb_y != 0 {
                    add_blocklist(&mut blocklist, &mut blocklist_length, &mut fixed, mb_x, mb_y - 1, (mb_xy as isize - mb_stride) as usize);
                }
                if mb_x + 1 < mb_width {
                    add_blocklist(&mut blocklist, &mut blocklist_length, &mut fixed, mb_x + 1, mb_y, (mb_xy as isize + 1) as usize);
                }
                if mb_y + 1 < mb_height {
                    add_blocklist(&mut blocklist, &mut blocklist_length, &mut fixed, mb_x, mb_y + 1, (mb_xy as isize + mb_stride) as usize);
                }
            }
        }
    }

    loop {
        let mut changed: i32;
        let mut none_left: bool;

        none_left = true;
        changed = 1;
        let mut pass: i32 = 0;
        while (changed != 0 || pass < 2) && pass < 10 {
            changed = 0;
            let mut blocklist_index: usize = 0;
            while blocklist_index < blocklist_length {
                let mb_x = blocklist[blocklist_index][0];
                let mb_y = blocklist[blocklist_index][1];
                let mb_xy = (mb_x as isize + mb_y as isize * mb_stride) as usize;
                let mut mv_predictor = [[0i32; 2]; 8];
                let mut ref_ = [0i32; 8];
                let mut pred_count: usize;
                let mut j: usize;
                let mut best_score: i32;
                let mut best_pred: usize;
                let mot_index: isize;
                let prev_x: i32;
                let prev_y: i32;
                let prev_ref: i32;

                if (mb_x ^ mb_y ^ pass) & 1 != 0 {
                    blocklist_index += 1;
                    continue;
                }
                debug_assert_ne!(fixed[mb_xy], MV_FROZEN, "av_assert2");

                debug_assert!(!is_intra(s.cur_pic.mb_type[mb_xy]), "av_assert1");
                debug_assert!(er_pic_present(&s.last_pic) && er_pic_data0_present(&s.last_pic), "av_assert1");

                let mut jbits: u8 = 0;
                if mb_x > 0 {
                    jbits |= fixed[(mb_xy as isize - 1) as usize];
                }
                if mb_x + 1 < mb_width {
                    jbits |= fixed[(mb_xy as isize + 1) as usize];
                }
                if mb_y > 0 {
                    jbits |= fixed[(mb_xy as isize - mb_stride) as usize];
                }
                if mb_y + 1 < mb_height {
                    jbits |= fixed[(mb_xy as isize + mb_stride) as usize];
                }

                debug_assert!(jbits & MV_FROZEN != 0, "av_assert2");

                if (jbits & MV_CHANGED) == 0 && pass > 1 {
                    blocklist_index += 1;
                    continue;
                }

                none_left = false;
                pred_count = 0;
                mot_index = (mb_x as isize + mb_y as isize * mot_stride) * mot_step;

                if mb_x > 0 && fixed[(mb_xy as isize - 1) as usize] > 1 {
                    let mv = s.cur_pic.motion_val[0][(mot_index - mot_step) as usize];
                    mv_predictor[pred_count][0] = mv[0] as i32;
                    mv_predictor[pred_count][1] = mv[1] as i32;
                    ref_[pred_count] = s.cur_pic.ref_index[0][4 * (mb_xy as isize - 1) as usize] as i32;
                    pred_count += 1;
                }
                if mb_x + 1 < mb_width && fixed[(mb_xy as isize + 1) as usize] > 1 {
                    let mv = s.cur_pic.motion_val[0][(mot_index + mot_step) as usize];
                    mv_predictor[pred_count][0] = mv[0] as i32;
                    mv_predictor[pred_count][1] = mv[1] as i32;
                    ref_[pred_count] = s.cur_pic.ref_index[0][4 * (mb_xy as isize + 1) as usize] as i32;
                    pred_count += 1;
                }
                if mb_y > 0 && fixed[(mb_xy as isize - mb_stride) as usize] > 1 {
                    let mv = s.cur_pic.motion_val[0][(mot_index - mot_stride * mot_step) as usize];
                    mv_predictor[pred_count][0] = mv[0] as i32;
                    mv_predictor[pred_count][1] = mv[1] as i32;
                    ref_[pred_count] = s.cur_pic.ref_index[0][4 * (mb_xy as isize - s.mb_stride) as usize] as i32;
                    pred_count += 1;
                }
                if mb_y + 1 < mb_height && fixed[(mb_xy as isize + mb_stride) as usize] > 1 {
                    let mv = s.cur_pic.motion_val[0][(mot_index + mot_stride * mot_step) as usize];
                    mv_predictor[pred_count][0] = mv[0] as i32;
                    mv_predictor[pred_count][1] = mv[1] as i32;
                    ref_[pred_count] = s.cur_pic.ref_index[0][4 * (mb_xy as isize + s.mb_stride) as usize] as i32;
                    pred_count += 1;
                }
                if pred_count == 0 {
                    blocklist_index += 1;
                    continue;
                }

                if pred_count > 1 {
                    let mut sum_x = 0i32;
                    let mut sum_y = 0i32;
                    let mut sum_r = 0i32;
                    let mut max_x: i32;
                    let mut max_y: i32;
                    let mut min_x: i32;
                    let mut min_y: i32;
                    let mut max_r: i32;
                    let mut min_r: i32;
                    let mut skip_mean_and_median = false;

                    j = 0;
                    while j < pred_count {
                        sum_x += mv_predictor[j][0];
                        sum_y += mv_predictor[j][1];
                        sum_r += ref_[j];
                        if j != 0 && ref_[j] != ref_[j - 1] {
                            skip_mean_and_median = true;
                            break;
                        }
                        j += 1;
                    }

                    if !skip_mean_and_median {
                        // mean
                        mv_predictor[pred_count][0] = sum_x / j as i32;
                        mv_predictor[pred_count][1] = sum_y / j as i32;
                        ref_[pred_count] = sum_r / j as i32;

                        // median
                        if pred_count >= 3 {
                            min_y = 99999;
                            min_x = 99999;
                            min_r = 99999;
                            max_y = -99999;
                            max_x = -99999;
                            max_r = -99999;
                        } else {
                            min_x = 0;
                            min_y = 0;
                            max_x = 0;
                            max_y = 0;
                            min_r = 0;
                            max_r = 0;
                        }
                        for j in 0..pred_count {
                            max_x = ffmax(max_x, mv_predictor[j][0]);
                            max_y = ffmax(max_y, mv_predictor[j][1]);
                            max_r = ffmax(max_r, ref_[j]);
                            min_x = ffmin(min_x, mv_predictor[j][0]);
                            min_y = ffmin(min_y, mv_predictor[j][1]);
                            min_r = ffmin(min_r, ref_[j]);
                        }
                        mv_predictor[pred_count + 1][0] = sum_x - max_x - min_x;
                        mv_predictor[pred_count + 1][1] = sum_y - max_y - min_y;
                        ref_[pred_count + 1] = sum_r - max_r - min_r;

                        if pred_count == 4 {
                            mv_predictor[pred_count + 1][0] /= 2;
                            mv_predictor[pred_count + 1][1] /= 2;
                            ref_[pred_count + 1] /= 2;
                        }
                        pred_count += 2;
                    }
                }

                // skip_mean_and_median:
                // zero MV
                mv_predictor[pred_count][0] = 0;
                mv_predictor[pred_count][1] = 0;
                ref_[pred_count] = 0;
                pred_count += 1;

                prev_x = s.cur_pic.motion_val[0][mot_index as usize][0] as i32;
                prev_y = s.cur_pic.motion_val[0][mot_index as usize][1] as i32;
                prev_ref = s.cur_pic.ref_index[0][4 * mb_xy] as i32;

                // last MV
                mv_predictor[pred_count][0] = prev_x;
                mv_predictor[pred_count][1] = prev_y;
                ref_[pred_count] = prev_ref;
                pred_count += 1;

                best_pred = 0;
                best_score = 256 * 256 * 256 * 64;
                j = 0;
                while j < pred_count {
                    let linesize0 = mpv.cur_pic.linesize[0];
                    let mut score: i32 = 0;
                    // uint8_t *src = s->cur_pic.f->data[0] + mb_x*16 + mb_y*16*linesize[0]
                    let base = (mb_x as isize * 16 + mb_y as isize * 16 * linesize0) as usize;

                    {
                        let mv = std::rc::Rc::make_mut(&mut s.cur_pic.motion_val[0]);
                        mv[mot_index as usize][0] = mv_predictor[j][0] as i16;
                        mv[mot_index as usize][1] = mv_predictor[j][1] as i16;
                    }
                    s.mv[0][0][0] = mv_predictor[j][0];
                    s.mv[0][0][1] = mv_predictor[j][1];

                    // predictor intra or otherwise not available
                    if ref_[j] < 0 {
                        j += 1;
                        continue;
                    }

                    if let Some(decode_mb) = decode_mb {
                        decode_mb(mpv, ref_[j], MV_DIR_FORWARD, MV_TYPE_16X16, &s.mv, mb_x, mb_y, 0, 0);
                    }

                    let src = &mpv.cur_pic.data[0];
                    if mb_x > 0 && fixed[(mb_xy as isize - 1) as usize] > 1 {
                        for k in 0..16 {
                            let p = (base as isize + k as isize * linesize0 - 1) as usize;
                            let q = (base as isize + k as isize * linesize0) as usize;
                            score += ffabs(src[p] as i32 - src[q] as i32);
                        }
                    }
                    if mb_x + 1 < mb_width && fixed[(mb_xy as isize + 1) as usize] > 1 {
                        for k in 0..16 {
                            let p = (base as isize + k as isize * linesize0 + 15) as usize;
                            let q = (base as isize + k as isize * linesize0 + 16) as usize;
                            score += ffabs(src[p] as i32 - src[q] as i32);
                        }
                    }
                    if mb_y > 0 && fixed[(mb_xy as isize - mb_stride) as usize] > 1 {
                        for k in 0..16 {
                            let p = (base as isize + k as isize - linesize0) as usize;
                            let q = (base as isize + k as isize) as usize;
                            score += ffabs(src[p] as i32 - src[q] as i32);
                        }
                    }
                    if mb_y + 1 < mb_height && fixed[(mb_xy as isize + mb_stride) as usize] > 1 {
                        for k in 0..16 {
                            let p = (base as isize + k as isize + linesize0 * 15) as usize;
                            let q = (base as isize + k as isize + linesize0 * 16) as usize;
                            score += ffabs(src[p] as i32 - src[q] as i32);
                        }
                    }

                    if score <= best_score {
                        // <= will favor the last MV
                        best_score = score;
                        best_pred = j;
                    }
                    j += 1;
                }
                s.mv[0][0][0] = mv_predictor[best_pred][0];
                s.mv[0][0][1] = mv_predictor[best_pred][1];

                for i in 0..mot_step {
                    for j in 0..mot_step {
                        let idx = (mot_index + i + j * mot_stride) as usize;
                        let mv = std::rc::Rc::make_mut(&mut s.cur_pic.motion_val[0]);
                        mv[idx][0] = s.mv[0][0][0] as i16;
                        mv[idx][1] = s.mv[0][0][1] as i16;
                    }
                }

                if let Some(decode_mb) = decode_mb {
                    decode_mb(mpv, ref_[best_pred], MV_DIR_FORWARD, MV_TYPE_16X16, &s.mv, mb_x, mb_y, 0, 0);
                }

                if s.mv[0][0][0] != prev_x || s.mv[0][0][1] != prev_y {
                    fixed[mb_xy] = MV_CHANGED;
                    changed += 1;
                } else {
                    fixed[mb_xy] = MV_UNCHANGED;
                }
                blocklist_index += 1;
            }
            pass += 1;
        }

        if none_left {
            return;
        }

        let mut next_blocklist_length: usize = 0;

        for blocklist_index in 0..blocklist_length {
            let mb_x = blocklist[blocklist_index][0];
            let mb_y = blocklist[blocklist_index][1];
            let mb_xy = (mb_x as isize + mb_y as isize * mb_stride) as usize;

            if fixed[mb_xy] & (MV_CHANGED | MV_UNCHANGED | MV_FROZEN) != 0 {
                fixed[mb_xy] = MV_FROZEN;
                if mb_x > 0 {
                    add_blocklist(&mut next_blocklist, &mut next_blocklist_length, &mut fixed, mb_x - 1, mb_y, (mb_xy as isize - 1) as usize);
                }
                if mb_y > 0 {
                    add_blocklist(&mut next_blocklist, &mut next_blocklist_length, &mut fixed, mb_x, mb_y - 1, (mb_xy as isize - mb_stride) as usize);
                }
                if mb_x + 1 < mb_width {
                    add_blocklist(&mut next_blocklist, &mut next_blocklist_length, &mut fixed, mb_x + 1, mb_y, (mb_xy as isize + 1) as usize);
                }
                if mb_y + 1 < mb_height {
                    add_blocklist(&mut next_blocklist, &mut next_blocklist_length, &mut fixed, mb_x, mb_y + 1, (mb_xy as isize + mb_stride) as usize);
                }
            }
        }
        debug_assert!(next_blocklist_length <= mb_height.wrapping_mul(mb_width) as usize, "av_assert0");
        // FFSWAP(int, blocklist_length, next_blocklist_length);
        std::mem::swap(&mut blocklist_length, &mut next_blocklist_length);
        // FFSWAP(void*, blocklist, next_blocklist);
        std::mem::swap(&mut blocklist, &mut next_blocklist);
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” is_intra_more_likely
// ============================================================================

/// `static int is_intra_more_likely(ERContext *s)`.
pub fn is_intra_more_likely(s: &mut ERContext, mpv: &mut MpegEncContext) -> i32 {
    let mut is_intra_likely: i32;
    let mut undamaged_count: i32;
    let skip_amount: i32;
    let mut j: i32;

    if !er_pic_present(&s.last_pic) || !er_pic_data0_present(&s.last_pic) {
        return 1; // no previous frame available -> use spatial prediction
    }

    if s.avctx.error_concealment & FF_EC_FAVOR_INTER != 0 {
        return 0;
    }

    undamaged_count = 0;
    for i in 0..s.mb_num {
        let mb_xy = s.mb_index2xy[i as usize] as usize;
        let error = s.error_status_table[mb_xy];
        if !((error as u32) & ER_DC_ERROR != 0 && (error as u32) & ER_MV_ERROR != 0) {
            undamaged_count += 1;
        }
    }

    if undamaged_count < 5 {
        return 0; // almost all MBs damaged -> use temporal prediction
    }

    skip_amount = ffmax(undamaged_count / 50, 1); // check only up to 50 MBs
    is_intra_likely = 0;

    j = 0;
    for mb_y in 0..s.mb_height - 1 {
        for mb_x in 0..s.mb_width {
            let mb_xy = (mb_x as isize + mb_y as isize * s.mb_stride) as usize;
            let error = s.error_status_table[mb_xy];
            if (error as u32) & ER_DC_ERROR != 0 && (error as u32) & ER_MV_ERROR != 0 {
                continue; // skip damaged
            }

            j += 1;
            // skip a few to speed things up
            if j % skip_amount != 0 {
                continue;
            }

            if s.cur_pic.f.as_ref().is_some_and(|f| f.pict_type == AV_PICTURE_TYPE_I) {
                let linesize0 = mpv.cur_pic.linesize[0];
                // uint8_t *mb_ptr = s->cur_pic.f->data[0] + mb_x*16 + mb_y*16*linesize[0]
                let mb_off = (mb_x as isize * 16 + mb_y as isize * 16 * linesize0) as usize;
                // uint8_t *last_mb_ptr = s->last_pic.f->data[0] + mb_x*16 + mb_y*16*linesize[0]
                // (C uses the *cur_pic* linesize for the last_pic pointer too)
                let last_off = mb_off;
                // ff_thread_progress_await(s->last_pic.progress, mb_y): no-op
                let sad = s.sad;
                if let Some(sad) = sad {
                    let last_plane = &mpv.last_pic.data[0];
                    let cur_plane = &mpv.cur_pic.data[0];
                    let last_mb = &last_plane[last_off..];
                    let cur_mb = &cur_plane[mb_off..];
                    is_intra_likely += sad(last_mb, cur_mb, linesize0, 16);
                    // s->sad(NULL, last_mb_ptr, last_mb_ptr + linesize[0]*16, linesize[0], 16)
                    let last_mb2 = &last_plane[(last_off as isize + linesize0 * 16) as usize..];
                    is_intra_likely -= sad(last_mb, last_mb2, linesize0, 16);
                }
            } else {
                if is_intra(s.cur_pic.mb_type[mb_xy]) {
                    is_intra_likely += 1;
                } else {
                    is_intra_likely -= 1;
                }
            }
        }
    }
    (is_intra_likely > 0) as i32
}

// ============================================================================
// libavcodec/error_resilience.c â€” er_supported
// ============================================================================

/// `static int er_supported(ERContext *s)`.
pub fn er_supported(s: &ERContext) -> bool {
    if s.avctx.hwaccel || !er_pic_present(&s.cur_pic) || s.cur_pic.field_picture != 0 {
        return false;
    }
    true
}

// ============================================================================
// libavcodec/error_resilience.c â€” ff_er_add_slice
// ============================================================================

/// `void ff_er_add_slice(ERContext *s, int startx, int starty, int endx,
/// int endy, int status)`.
///
/// Add a slice.  `endx` is the x component of the last macroblock (can be -1
/// for the last of the previous line); `status` the status at the end
/// (`ER_MV_END`, `ER_AC_ERROR`, â€¦).
pub fn ff_er_add_slice(
    s: &mut ERContext,
    startx: i32,
    starty: i32,
    endx: i32,
    endy: i32,
    status: u32,
) {
    let start_i = av_clip(
        startx.wrapping_add(starty.wrapping_mul(s.mb_width)),
        0,
        s.mb_num - 1,
    );
    let end_i = av_clip(endx.wrapping_add(endy.wrapping_mul(s.mb_width)), 0, s.mb_num);
    let start_xy = s.mb_index2xy[start_i as usize] as usize;
    let end_xy = s.mb_index2xy[end_i as usize] as usize;
    let mut mask: u32 = u32::MAX;

    if s.avctx.hwaccel {
        return;
    }

    if start_i > end_i || start_xy > end_xy {
        // av_log(... "internal error, slice end before start\n");
        return;
    }

    if s.avctx.error_concealment == 0 {
        return;
    }

    mask &= !VP_START;
    if status & (ER_AC_ERROR | ER_AC_END) != 0 {
        mask &= !(ER_AC_ERROR | ER_AC_END);
        s.error_count = s.error_count.wrapping_add(start_i.wrapping_sub(end_i).wrapping_sub(1));
    }
    if status & (ER_DC_ERROR | ER_DC_END) != 0 {
        mask &= !(ER_DC_ERROR | ER_DC_END);
        s.error_count = s.error_count.wrapping_add(start_i.wrapping_sub(end_i).wrapping_sub(1));
    }
    if status & (ER_MV_ERROR | ER_MV_END) != 0 {
        mask &= !(ER_MV_ERROR | ER_MV_END);
        s.error_count = s.error_count.wrapping_add(start_i.wrapping_sub(end_i).wrapping_sub(1));
    }

    if status & ER_MB_ERROR != 0 {
        s.error_occurred = 1;
        s.error_count = i32::MAX;
    }

    if mask == !0x7F {
        s.error_status_table[start_xy..end_xy].fill(0);
    } else {
        for i in start_xy..end_xy {
            s.error_status_table[i] &= mask as u8;
        }
    }

    if end_i == s.mb_num {
        s.error_count = i32::MAX;
    } else {
        s.error_status_table[end_xy] &= mask as u8;
        s.error_status_table[end_xy] |= status as u8;
    }

    s.error_status_table[start_xy] |= VP_START as u8;

    if start_xy > 0
        && (s.avctx.active_thread_type & FF_THREAD_SLICE) == 0
        && er_supported(s)
        && s.avctx.skip_top.wrapping_mul(s.mb_width) < start_i
    {
        let mut prev_status = s.error_status_table[s.mb_index2xy[(start_i - 1) as usize] as usize];

        prev_status &= !(VP_START as u8);
        if prev_status != (ER_MV_END | ER_DC_END | ER_AC_END) as u8 {
            s.error_occurred = 1;
            s.error_count = i32::MAX;
        }
    }
}

// ============================================================================
// libavcodec/error_resilience.c â€” ff_er_frame_end
// ============================================================================

/// `void ff_er_frame_end(ERContext *s, int *decode_error_flags)` â€” integrated
/// entry point.
///
/// Takes the owning [`MpegEncContext`] and runs the concealment engine on
/// `mpv.er` (see module docs for the `std::mem::take` borrow-splitting).
pub fn ff_er_frame_end(mpv: &mut MpegEncContext, decode_error_flags: Option<&mut i32>) {
    let mut s = std::mem::take(&mut mpv.er);
    ff_er_frame_end_ctx(&mut s, mpv, decode_error_flags);
    mpv.er = s;
}

/// `void ff_er_frame_end(ERContext *s, int *decode_error_flags)` â€” low-level
/// entry point for callers that already hold a standalone [`ERContext`]
/// (e.g. a test harness).  `mpv` supplies the pixel planes and the
/// `decode_mb` opaque.
pub fn ff_er_frame_end_ctx(
    s: &mut ERContext,
    mpv: &mut MpegEncContext,
    decode_error_flags: Option<&mut i32>,
) {
    let linesize: [isize; MPV_MAX_PLANES];
    let mut i: i32;
    let mut error: u32;
    let mut dc_error: i32;
    let mut mv_error: i32;
    let mut ac_error: i32;
    let mut distance: i32;
    let threshold_part = [100i32, 100, 100, 0];
    let threshold: i32 = 50;
    let is_intra_likely: i32;
    let size: usize;
    let guessed_mb_type: u32;

    /* We do not support ER of field pictures yet,
     * though it should not crash if enabled. */
    if s.avctx.error_concealment == 0
        || s.error_count == 0
        || s.avctx.lowres != 0
        || !er_supported(s)
        || s.error_count
            == 3 * s.mb_width
                * (s.avctx.skip_top.wrapping_add(s.avctx.skip_bottom))
    {
        return;
    }
    linesize = mpv.cur_pic.linesize;

    if s.avctx.codec_id == AV_CODEC_ID_MPEG2VIDEO
        && (mpv.height.wrapping_add(15) & 16) != 0
        && s.error_count
            == 3 * s.mb_width
                * (s.avctx.skip_top
                    .wrapping_add(s.avctx.skip_bottom)
                    .wrapping_add(1))
    {
        // C: for (mb_x = 0; mb_x < s->mb_width; mb_x++) { status = ...; if
        // (status != 0x7F) break; } if (mb_x == s->mb_width) { log; return; }
        let mut mx = 0i32;
        while mx < s.mb_width {
            let status = s.error_status_table
                [mx as usize + (s.mb_height - 1) as usize * s.mb_stride as usize];
            if status != 0x7F {
                break;
            }
            mx += 1;
        }
        if mx == s.mb_width {
            // av_log(AV_LOG_DEBUG, "ignoring last missing slice\n");
            return;
        }
    }

    if er_pic_present(&s.last_pic) {
        let mismatch = {
            let (lf, cf) = (s.last_pic.f.as_ref().unwrap(), s.cur_pic.f.as_ref().unwrap());
            lf.width != cf.width || lf.height != cf.height || lf.format != cf.format
        };
        if mismatch {
            // av_log(AV_LOG_WARNING, "Cannot use previous picture in error concealment\n");
            s.last_pic = ERPicture::default();
        }
    }
    if er_pic_present(&s.next_pic) {
        let mismatch = {
            let (nf, cf) = (s.next_pic.f.as_ref().unwrap(), s.cur_pic.f.as_ref().unwrap());
            nf.width != cf.width || nf.height != cf.height || nf.format != cf.format
        };
        if mismatch {
            // av_log(AV_LOG_WARNING, "Cannot use next picture in error concealment\n");
            s.next_pic = ERPicture::default();
        }
    }

    if s.cur_pic.motion_val[0].is_empty() || s.cur_pic.ref_index[0].is_empty() {
        // av_log(AV_LOG_ERROR, "Warning MVs not available\n");
        size = s.b8_stride.wrapping_mul(2) as usize * s.mb_height as usize;
        for idx in 0..2 {
            s.ref_index[idx] = std::rc::Rc::new(vec![0i8; s.mb_stride.wrapping_mul(s.mb_height as isize) as usize * 4]);
            s.motion_val_base[idx] = std::rc::Rc::new(vec![[0i16; 2]; size + 4]);
            s.cur_pic.ref_index[idx] = s.ref_index[idx].clone();
            s.cur_pic.motion_val[idx] = s.motion_val_base[idx].clone();
        }
    }

    if s.avctx.debug & FF_DEBUG_ER != 0 {
        // av_log per-MB status dump (no-op in this port).
    }

    /* handle overlapping slices */
    for error_type in 1..=3 {
        let mut end_ok = 0u32;

        i = s.mb_num - 1;
        while i >= 0 {
            let mb_xy = s.mb_index2xy[i as usize] as usize;
            let error = s.error_status_table[mb_xy] as u32;

            if error & (1 << error_type) != 0 {
                end_ok = 1;
            }
            if error & (8 << error_type) != 0 {
                end_ok = 1;
            }

            if end_ok == 0 {
                s.error_status_table[mb_xy] |= (1 << error_type) as u8;
            }

            if error & VP_START != 0 {
                end_ok = 0;
            }
            i -= 1;
        }
    }

    /* handle slices with partitions of different length */
    if s.partitioned_frame != 0 {
        let mut end_ok = 0u32;

        i = s.mb_num - 1;
        while i >= 0 {
            let mb_xy = s.mb_index2xy[i as usize] as usize;
            let error = s.error_status_table[mb_xy] as u32;

            if error & ER_AC_END != 0 {
                end_ok = 0;
            }
            if error & ER_MV_END != 0 || error & ER_DC_END != 0 || error & ER_AC_ERROR != 0 {
                end_ok = 1;
            }

            if end_ok == 0 {
                s.error_status_table[mb_xy] |= ER_AC_ERROR as u8;
            }

            if error & VP_START != 0 {
                end_ok = 0;
            }
            i -= 1;
        }
    }

    /* handle missing slices */
    // NOTE: the crate's `mpeg_er::Avctx` does not model `err_recognition`
    // (always 0 here), so the AV_EF_EXPLODE branch is dead code in this build.
    // It is ported for completeness behind the always-zero `err_recognition`.
    let err_recognition: i64 = 0;
    if err_recognition & AV_EF_EXPLODE != 0 {
        let mut end_ok = 1u32;

        // FIXME + 100 hack
        i = s.mb_num - 2;
        while i >= s.mb_width + 100 {
            let mb_xy = s.mb_index2xy[i as usize] as usize;
            let error1 = s.error_status_table[mb_xy];
            let error2 = s.error_status_table[s.mb_index2xy[(i + 1) as usize] as usize];

            if error1 & VP_START as u8 != 0 {
                end_ok = 1;
            }

            if error2 == (VP_START | ER_MB_ERROR | ER_MB_END) as u8
                && error1 != (VP_START | ER_MB_ERROR | ER_MB_END) as u8
                && (error1 & ER_AC_END as u8 != 0
                    || error1 & ER_DC_END as u8 != 0
                    || error1 & ER_MV_END as u8 != 0)
            {
                // end & uninit
                end_ok = 0;
            }

            if end_ok == 0 {
                s.error_status_table[mb_xy] |= ER_MB_ERROR as u8;
            }
            i -= 1;
        }
    }

    /* backward mark errors */
    distance = 9999999;
    for error_type in 1..=3 {
        i = s.mb_num - 1;
        while i >= 0 {
            let mb_xy = s.mb_index2xy[i as usize] as usize;
            let error = s.error_status_table[mb_xy] as u32;

            if s.mbskip_table.is_empty() || s.mbskip_table[mb_xy] == 0 {
                // FIXME partition specific
                distance += 1;
            }
            if error & (1 << error_type) != 0 {
                distance = 0;
            }

            if s.partitioned_frame != 0 {
                if distance < threshold_part[(error_type - 1) as usize] {
                    s.error_status_table[mb_xy] |= (1 << error_type) as u8;
                }
            } else {
                if distance < threshold {
                    s.error_status_table[mb_xy] |= (1 << error_type) as u8;
                }
            }

            if error & VP_START != 0 {
                distance = 9999999;
            }
            i -= 1;
        }
    }

    /* forward mark errors */
    error = 0;
    i = 0;
    while i < s.mb_num {
        let mb_xy = s.mb_index2xy[i as usize] as usize;
        let old_error = s.error_status_table[mb_xy] as u32;

        if old_error & VP_START != 0 {
            error = old_error & ER_MB_ERROR;
        } else {
            error |= old_error & ER_MB_ERROR;
            s.error_status_table[mb_xy] |= error as u8;
        }
        i += 1;
    }

    /* handle not partitioned case */
    if s.partitioned_frame == 0 {
        for i in 0..s.mb_num {
            let mb_xy = s.mb_index2xy[i as usize] as usize;
            let mut error = s.error_status_table[mb_xy] as u32;
            if error & ER_MB_ERROR != 0 {
                error |= ER_MB_ERROR;
            }
            s.error_status_table[mb_xy] = error as u8;
        }
    }

    dc_error = 0;
    ac_error = 0;
    mv_error = 0;
    for i in 0..s.mb_num {
        let mb_xy = s.mb_index2xy[i as usize] as usize;
        let error = s.error_status_table[mb_xy] as u32;
        if error & ER_DC_ERROR != 0 {
            dc_error += 1;
        }
        if error & ER_AC_ERROR != 0 {
            ac_error += 1;
        }
        if error & ER_MV_ERROR != 0 {
            mv_error += 1;
        }
    }
    // av_log(AV_LOG_INFO, "concealing %d DC, %d AC, %d MV errors in %c frame\n", ...);
    let _ = (dc_error, ac_error, mv_error);

    if let Some(flags) = decode_error_flags {
        *flags |= FF_DECODE_ERROR_CONCEALMENT_ACTIVE;
    } else if let Some(f) = s.cur_pic.f.as_mut() {
        // NOTE: the crate's ERPicture owns its AVFrame by value, so this
        // write does not persist past the ERPicture reset below (C writes the
        // heap AVFrame through a pointer).  Pass `decode_error_flags` to
        // observe the flag.
        f.decode_error_flags |= FF_DECODE_ERROR_CONCEALMENT_ACTIVE;
    }

    is_intra_likely = is_intra_more_likely(s, mpv);

    /* set unknown mb-type to most likely */
    guessed_mb_type = if is_intra_likely != 0 {
        MB_TYPE_INTRA4x4
    } else {
        MB_TYPE_16X16
            | if s.avctx.codec_id == AV_CODEC_ID_H264 {
                MB_TYPE_L0
            } else {
                MB_TYPE_FORWARD_MV
            }
    };
    for i in 0..s.mb_num {
        let mb_xy = s.mb_index2xy[i as usize] as usize;
        let error = s.error_status_table[mb_xy] as u32;
        if !((error & ER_DC_ERROR != 0) && (error & ER_MV_ERROR != 0)) {
            continue;
        }

        {
            let mt = std::rc::Rc::make_mut(&mut s.cur_pic.mb_type);
            mt[mb_xy] = guessed_mb_type;
        }
    }

    // change inter to intra blocks if no reference frames are available
    if !(er_pic_present(&s.last_pic) && er_pic_data0_present(&s.last_pic))
        && !(er_pic_present(&s.next_pic) && er_pic_data0_present(&s.next_pic))
    {
        for i in 0..s.mb_num {
            let mb_xy = s.mb_index2xy[i as usize] as usize;
            if !is_intra(s.cur_pic.mb_type[mb_xy]) {
                let mt = std::rc::Rc::make_mut(&mut s.cur_pic.mb_type);
                mt[mb_xy] = MB_TYPE_INTRA4x4;
            }
        }
    }

    /* handle inter blocks with damaged AC */
    for mb_y in 0..s.mb_height {
        for mb_x in 0..s.mb_width {
            let mb_xy = (mb_x as isize + mb_y as isize * s.mb_stride) as usize;
            let mb_type = s.cur_pic.mb_type[mb_xy];
            let dir = if er_pic_present(&s.last_pic) && er_pic_data0_present(&s.last_pic) {
                0usize
            } else {
                1usize
            };
            let mv_dir = if dir == 0 { MV_DIR_FORWARD } else { MV_DIR_BACKWARD };
            let mv_type: i32;

            let error = s.error_status_table[mb_xy] as u32;

            if is_intra(mb_type) {
                continue; // intra
            }
            if error & ER_MV_ERROR != 0 {
                continue; // inter with damaged MV
            }
            if error & ER_AC_ERROR == 0 {
                continue; // undamaged inter
            }

            if is_8x8(mb_type) {
                let mb_index = mb_x as isize * 2 + mb_y as isize * 2 * s.b8_stride;
                mv_type = MV_TYPE_8X8;
                for j in 0..4 {
                    let idx = (mb_index + (j & 1) as isize + (j >> 1) as isize * s.b8_stride) as usize;
                    s.mv[0][j][0] = s.cur_pic.motion_val[dir][idx][0] as i32;
                    s.mv[0][j][1] = s.cur_pic.motion_val[dir][idx][1] as i32;
                }
            } else {
                mv_type = MV_TYPE_16X16;
                let idx = (mb_x as isize * 2 + mb_y as isize * 2 * s.b8_stride) as usize;
                s.mv[0][0][0] = s.cur_pic.motion_val[dir][idx][0] as i32;
                s.mv[0][0][1] = s.cur_pic.motion_val[dir][idx][1] as i32;
            }

            if let Some(decode_mb) = s.decode_mb {
                decode_mb(mpv, 0, mv_dir, mv_type, &s.mv, mb_x, mb_y, 0, 0);
            }
        }
    }

    /* guess MVs */
    if s.cur_pic.f.as_ref().is_some_and(|f| f.pict_type == AV_PICTURE_TYPE_B) {
        for mb_y in 0..s.mb_height {
            for mb_x in 0..s.mb_width {
                let xy = mb_x as isize * 2 + mb_y as isize * 2 * s.b8_stride;
                let mb_xy = (mb_x as isize + mb_y as isize * s.mb_stride) as usize;
                let mb_type = s.cur_pic.mb_type[mb_xy];
                let mut mv_dir = MV_DIR_FORWARD | MV_DIR_BACKWARD;

                let error = s.error_status_table[mb_xy] as u32;

                if is_intra(mb_type) {
                    continue;
                }
                if error & ER_MV_ERROR == 0 {
                    continue; // inter with undamaged MV
                }
                if error & ER_AC_ERROR == 0 {
                    continue; // undamaged inter
                }

                if !(er_pic_present(&s.last_pic) && er_pic_data0_present(&s.last_pic)) {
                    mv_dir &= !MV_DIR_FORWARD;
                }
                if !(er_pic_present(&s.next_pic) && er_pic_data0_present(&s.next_pic)) {
                    mv_dir &= !MV_DIR_BACKWARD;
                }

                if s.pp_time != 0 {
                    let time_pp = s.pp_time as i32;
                    let time_pb = s.pb_time as i32;

                    debug_assert_ne!(s.avctx.codec_id, AV_CODEC_ID_H264, "av_assert0");
                    // ff_thread_progress_await(s->next_pic.progress, mb_y): no-op

                    let nmv = s.next_pic.motion_val[0][xy as usize];
                    s.mv[0][0][0] = (nmv[0] as i32).wrapping_mul(time_pb) / time_pp;
                    s.mv[0][0][1] = (nmv[1] as i32).wrapping_mul(time_pb) / time_pp;
                    s.mv[1][0][0] = (nmv[0] as i32).wrapping_mul(time_pb - time_pp) / time_pp;
                    s.mv[1][0][1] = (nmv[1] as i32).wrapping_mul(time_pb - time_pp) / time_pp;
                } else {
                    s.mv[0][0][0] = 0;
                    s.mv[0][0][1] = 0;
                    s.mv[1][0][0] = 0;
                    s.mv[1][0][1] = 0;
                }

                if let Some(decode_mb) = s.decode_mb {
                    decode_mb(mpv, 0, mv_dir, MV_TYPE_16X16, &s.mv, mb_x, mb_y, 0, 0);
                }
            }
        }
    } else {
        guess_mv(s, mpv);
    }

    /* fill DC for inter blocks */
    for mb_y in 0..s.mb_height {
        for mb_x in 0..s.mb_width {
            let mb_xy = (mb_x as isize + mb_y as isize * s.mb_stride) as usize;
            let mb_type = s.cur_pic.mb_type[mb_xy];

            if is_intra(mb_type) && s.partitioned_frame != 0 {
                continue;
            }

            let ls0 = linesize[0];
            let ls1 = linesize[1];
            let ls2 = linesize[2];
            let dest_y = (mb_x as isize * 16 + mb_y as isize * 16 * ls0) as usize;
            let dest_cb = (mb_x as isize * 8 + mb_y as isize * 8 * ls1) as usize;
            let dest_cr = (mb_x as isize * 8 + mb_y as isize * 8 * ls2) as usize;

            let dc_off0 = s.dc_val.off[0];
            let b8_stride = s.b8_stride;
            let mb_stride = s.mb_stride;
            {
                let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
                for n in 0..4 {
                    let mut dc: i32 = 0;
                    for y in 0..8 {
                        for x in 0..8 {
                            dc += mpv.cur_pic.data[0]
                                [dest_y + x as usize + (n & 1) as usize * 8 + (y as usize + (n >> 1) as usize * 8) * ls0 as usize]
                                as i32;
                        }
                    }
                    let idx = dc_off0
                        + (mb_x.wrapping_mul(2) as isize + (n & 1) as isize
                            + (mb_y.wrapping_mul(2) as isize + (n >> 1) as isize) * b8_stride)
                            as usize;
                    base[idx] = ((dc + 4) >> 3) as i16;
                }
            }

            if mpv.cur_pic.data[2].is_empty() {
                continue;
            }

            let dc_off1 = s.dc_val.off[1];
            let dc_off2 = s.dc_val.off[2];
            let mut dcu: i32 = 0;
            let mut dcv: i32 = 0;
            for y in 0..8 {
                for x in 0..8 {
                    dcu += mpv.cur_pic.data[1][dest_cb + x as usize + y as usize * ls1 as usize] as i32;
                    dcv += mpv.cur_pic.data[2][dest_cr + x as usize + y as usize * ls2 as usize] as i32;
                }
            }
            {
                let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
                let idx1 = dc_off1 + (mb_x as isize + mb_y as isize * mb_stride) as usize;
                let idx2 = dc_off2 + (mb_x as isize + mb_y as isize * mb_stride) as usize;
                base[idx1] = ((dcu + 4) >> 3) as i16;
                base[idx2] = ((dcv + 4) >> 3) as i16;
            }
        }
    }

    /* guess DC for damaged blocks */
    {
        let mb_type = s.cur_pic.mb_type.clone();
        let mb_stride = s.mb_stride;
        let off0 = s.dc_val.off[0];
        let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
        guess_dc(
            &s.error_status_table,
            &mb_type,
            mb_stride,
            &mut base[off0..],
            s.mb_width * 2,
            s.mb_height * 2,
            s.b8_stride,
            1,
        );
    }
    {
        let mb_type = s.cur_pic.mb_type.clone();
        let mb_stride = s.mb_stride;
        let off1 = s.dc_val.off[1];
        let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
        guess_dc(
            &s.error_status_table,
            &mb_type,
            mb_stride,
            &mut base[off1..],
            s.mb_width,
            s.mb_height,
            s.mb_stride,
            0,
        );
    }
    {
        let mb_type = s.cur_pic.mb_type.clone();
        let mb_stride = s.mb_stride;
        let off2 = s.dc_val.off[2];
        let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
        guess_dc(
            &s.error_status_table,
            &mb_type,
            mb_stride,
            &mut base[off2..],
            s.mb_width,
            s.mb_height,
            s.mb_stride,
            0,
        );
    }

    /* filter luma DC */
    {
        let off0 = s.dc_val.off[0];
        let base = std::rc::Rc::make_mut(&mut s.dc_val.base);
        filter181(
            &mut base[off0..],
            s.mb_width * 2,
            s.mb_height * 2,
            s.b8_stride,
        );
    }

    /* render DC only intra */
    for mb_y in 0..s.mb_height {
        for mb_x in 0..s.mb_width {
            let mb_xy = (mb_x as isize + mb_y as isize * s.mb_stride) as usize;
            let mb_type = s.cur_pic.mb_type[mb_xy];

            let error = s.error_status_table[mb_xy] as u32;

            if is_inter(mb_type) {
                continue;
            }
            if error & ER_AC_ERROR == 0 {
                continue; // undamaged
            }

            put_dc(s, mpv, mb_x, mb_y);
        }
    }

    if s.avctx.error_concealment & FF_EC_DEBLOCK != 0 {
        /* filter horizontal block boundaries */
        let ls0 = linesize[0];
        h_block_filter(
            s,
            &mut mpv.cur_pic.data[0],
            s.mb_width * 2,
            s.mb_height * 2,
            ls0,
            1,
        );

        /* filter vertical block boundaries */
        let ls0 = linesize[0];
        v_block_filter(
            s,
            &mut mpv.cur_pic.data[0],
            s.mb_width * 2,
            s.mb_height * 2,
            ls0,
            1,
        );

        if !mpv.cur_pic.data[2].is_empty() {
            let ls1 = linesize[1];
            let ls2 = linesize[2];
            h_block_filter(s, &mut mpv.cur_pic.data[1], s.mb_width, s.mb_height, ls1, 0);
            h_block_filter(s, &mut mpv.cur_pic.data[2], s.mb_width, s.mb_height, ls2, 0);
            v_block_filter(s, &mut mpv.cur_pic.data[1], s.mb_width, s.mb_height, ls1, 0);
            v_block_filter(s, &mut mpv.cur_pic.data[2], s.mb_width, s.mb_height, ls2, 0);
        }
    }

    /* clean a few tables */
    for i in 0..s.mb_num {
        let mb_xy = s.mb_index2xy[i as usize] as usize;
        let error = s.error_status_table[mb_xy] as u32;

        if !s.mbskip_table.is_empty()
            && !s.cur_pic.f.as_ref().is_some_and(|f| f.pict_type == AV_PICTURE_TYPE_B)
            && error & (ER_DC_ERROR | ER_MV_ERROR | ER_AC_ERROR) != 0
        {
            let t = std::rc::Rc::make_mut(&mut s.mbskip_table);
            t[mb_xy] = 0;
        }
        if !s.mbintra_table.is_empty() {
            let t = std::rc::Rc::make_mut(&mut s.mbintra_table);
            t[mb_xy] = 1;
        }
    }

    // memset(&s->cur_pic, 0, sizeof(ERPicture));
    // memset(&s->last_pic, 0, sizeof(ERPicture));
    // memset(&s->next_pic, 0, sizeof(ERPicture));
    s.cur_pic = ERPicture::default();
    s.last_pic = ERPicture::default();
    s.next_pic = ERPicture::default();

    // cleanup:
    for idx in 0..2 {
        s.ref_index[idx] = std::rc::Rc::new(Vec::new());
        s.motion_val_base[idx] = std::rc::Rc::new(Vec::new());
        s.cur_pic.ref_index[idx] = std::rc::Rc::new(Vec::new());
        s.cur_pic.motion_val[idx] = std::rc::Rc::new(Vec::new());
    }
}

