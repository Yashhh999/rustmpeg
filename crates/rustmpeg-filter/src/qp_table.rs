//! `libavfilter/qp_table.c` + `qp_table.h` (FFmpeg release/9.1) — literal
//! port of `ff_qp_table_extract()` and the `ff_norm_qscale()` static inline.
//!
//! # Coverage
//!
//! * [`ff_qp_table_extract`]: extract a libpostproc-compatible QP table —
//!   one 8-bit QP value per 16x16 macroblock, raster order — from the
//!   `AV_FRAME_DATA_VIDEO_ENC_PARAMS` side data of an [`AVFrame`].
//! * [`ff_norm_qscale`]: the `ff_norm_qscale()` inline from `qp_table.h`
//!   (halves MPEG-2 qscale factors).
//! * [`qp_table_extract`]: Rust-side convenience wrapper returning a
//!   [`QpTable`] instead of C-style out-params.
//! * The `AV_VIDEO_ENC_PARAMS_*` enum constants and the
//!   `AVERROR(ENOSYS)` / `AVERROR(ENOMEM)` return codes.
//!
//! # Mapping onto the local model
//!
//! * The C `int8_t **table` output becomes `&mut Option<Vec<i8>>`: the
//!   function always stores `None` first (C: `*table = NULL`), then `Some`
//!   only after a successful allocation. `av_free(table)` in C is the
//!   `Drop` of the `Vec`.
//! * The C `int *table_w`, `int *table_h`, `enum AVVideoEncParamsType
//! *qscale_type` optional outputs become `Option<&mut i32>` (the repo's
//!   established mapping for nullable C out-params).
//! * `AVFrame`/`AVFrameSideData` come from `rustmpeg-util`; the side data
//!   payload is read through [`av_video_enc_params_header`] and
//!   [`av_video_enc_params_block`], the safe-Rust equivalents of the C
//!   struct access. `av_video_enc_params_block()` returns `None` where C
//!   would read out of bounds (UB); that case is reported as
//!   `AVERROR(ENOSYS)` and is unreachable for side data produced by
//!   `av_video_enc_params_alloc()` / `av_video_enc_params_create_side_data()`.
//! * `*table = av_malloc(nb_mb)` uses [`av_malloc`] so the
//!   `max_alloc_size` (default `INT_MAX`) `AVERROR(ENOMEM)` policy is
//!   bit-exact. The C allocation is uninitialized and every byte is
//!   overwritten (`memset` or the block loop), so the zeroed Rust
//!   allocation is observationally identical.
//!
//! # Bit-exact integer math
//!
//! * `mb_h = (frame->height + 15) / 16` and `mb_w = (frame->width + 15) /
//!   16` are *signed* C expressions: `height + 15` wraps under `-fwrapv`
//!   ([`i32::wrapping_add`]), the division truncates toward zero (Rust
//!   `i32` `/`), and the result is converted to `unsigned int` (Rust `as
//!   u32`). Negative heights therefore produce huge `mb_h` values, e.g.
//!   `height = -32` -> `(-17) / 16 = -1` -> `0xFFFF_FFFF`.
//! * `nb_mb = mb_h * mb_w` is a wrapping `u32` multiply. The wrap is
//!   observable: `width = height = -32` gives `0xFFFF_FFFF * 0xFFFF_FFFF
//!   = 1`, so the table has exactly one byte.
//! * `memset(*table, par->qp, nb_mb)` converts the `int32_t qp` to
//!   `unsigned char`: `par.qp as u8` (mod 256), then reinterpreted as
//!   `i8`.
//! * `(*table)[block_idx] = par->qp + b->delta_qp` is a wrapping `i32`
//!   add ([`i32::wrapping_add`]) truncated to `i8` (Rust `as i8`, the
//!   same modulo-256 truncation gcc emits).
//! * `mb_w`/`mb_h` are stored into `int *` out-params: `u32 as i32`
//!   (implementation-defined in C, wrapping in gcc and Rust). E.g.
//!   `width = -32` yields `*table_w = -1`.
//! * `ff_norm_qscale`: `qscale >> 1` is an arithmetic shift (Rust `i32`
//!   `>>`), only for `AV_VIDEO_ENC_PARAMS_MPEG2`; every other type
//!   (including `NONE`, `VP9`, `H264` and invalid values) returns
//!   `qscale` unchanged.
//!
//! # Traps
//!
//! * `av_malloc(0)` is *not* `NULL` in FFmpeg: `av_malloc()` retries with
//!   a 1-byte allocation when `size == 0`. A zero-sized table
//!   (`nb_mb == 0`, e.g. `width = height = 0` or `width = -1`) is
//!   therefore a success with a non-NULL, zero-length table.
//! * `nb_mb > INT_MAX` (reachable with negative or `INT_MAX` dimensions)
//!   makes `av_malloc` fail -> `AVERROR(ENOMEM)`, *after* the type /
//!   `nb_blocks` validation.
//! * The type / `nb_blocks` validation happens *before* any allocation:
//!   `type` must be `MPEG2` or `H264`, and `nb_blocks` must be 0 or
//!   exactly `nb_mb`, else `AVERROR(ENOSYS)`.
//! * `av_frame_get_side_data()` returns the *first* side data of the
//!   requested type; duplicate `VIDEO_ENC_PARAMS` entries are ignored.
//! * A frame without `VIDEO_ENC_PARAMS` side data returns 0 with
//!   `*table == NULL` (not an error).
//!
//! # Documented limits
//!
//! * C reads `AVVideoEncParams`/`AVVideoBlockParams` straight from
//!   `sd->data` without checking `sd->size`; a truncated or otherwise
//!   malformed payload is UB upstream. The Rust port bounds-checks and
//!   returns `AVERROR(ENOSYS)` instead.
//! * C's `av_video_enc_params_block()` only asserts `idx < nb_blocks`
//!   (compiled out under `NDEBUG`); the Rust helper additionally requires
//!   `block_size >= sizeof(AVVideoBlockParams)` and the block to lie
//!   inside the payload.
//!
//! # Oracle
//!
//! `tests/oracle_filter_qp_table.rs` replays
//! `tests/fixtures/oracle_filter_qp_table.txt`, the transcript of a
//! gcc-compiled (`-O2 -fwrapv`) C harness that compiles the **verbatim**
//! release/9.1 `libavfilter/qp_table.c` + `qp_table.h` against the static
//! FFmpeg 9.1 build at `/home/vscode/ffmpeg9-inst` (git `08fe207`). The
//! harness (`tests/oracle_filter_qp_table/harness.c`) drives 3352
//! deterministic cases over both functions: every out-param NULL
//! combination, all `AVVideoEncParamsType` values (valid, invalid,
//! `INT_MIN`, `INT_MAX`), `qp`/`delta_qp` at the integer limits, the
//! `nb_blocks` mismatch paths, hand-crafted side data with
//! `block_size != sizeof(AVVideoBlockParams)` and
//! `blocks_offset != offsetof`, duplicate / foreign side data, extreme
//! dimensions (the `ENOMEM` and `nb_mb` wrap-to-1 paths) and a
//! deterministic parameter sweep. The transcript was verified
//! byte-identical under `-fsanitize=address,undefined` (no reports).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::unnecessary_wraps
)]

use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{AVFrame, av_frame_get_side_data, frame_side_data};
use rustmpeg_util::mem::{ENOMEM, av_malloc};
use rustmpeg_util::video_enc_params::{av_video_enc_params_block, av_video_enc_params_header};

/// POSIX `ENOSYS` (also the MSVC value).
pub const ENOSYS: i32 = 38;
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(ENOSYS);
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(ENOMEM);

/// `AV_VIDEO_ENC_PARAMS_NONE` (`enum AVVideoEncParamsType`).
pub const AV_VIDEO_ENC_PARAMS_NONE: i32 = -1;
/// `AV_VIDEO_ENC_PARAMS_VP9`.
pub const AV_VIDEO_ENC_PARAMS_VP9: i32 = 0;
/// `AV_VIDEO_ENC_PARAMS_H264`.
pub const AV_VIDEO_ENC_PARAMS_H264: i32 = 1;
/// `AV_VIDEO_ENC_PARAMS_MPEG2`.
pub const AV_VIDEO_ENC_PARAMS_MPEG2: i32 = 2;

/// `ff_norm_qscale()` — normalize the qscale factor.
///
/// Halves the qscale for `AV_VIDEO_ENC_PARAMS_MPEG2`; every other
/// `enum AVVideoEncParamsType` value (including invalid ones) is returned
/// unchanged. `qscale >> 1` is an arithmetic shift.
#[must_use]
pub fn ff_norm_qscale(qscale: i32, type_: i32) -> i32 {
    match type_ {
        AV_VIDEO_ENC_PARAMS_MPEG2 => qscale >> 1,
        _ => qscale,
    }
}

/// A libpostproc-compatible QP table: one 8-bit QP value per 16x16
/// macroblock, raster order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QpTable {
    /// The QP bytes (`int8_t *table` in C).
    pub table: Vec<i8>,
    /// Macroblock columns (`*table_w`).
    pub w: i32,
    /// Macroblock rows (`*table_h`).
    pub h: i32,
    /// `enum AVVideoEncParamsType` of the source side data (`*qscale_type`).
    pub qscale_type: i32,
}

/// `ff_qp_table_extract()` — extract a libpostproc-compatible QP table
/// from the `AV_FRAME_DATA_VIDEO_ENC_PARAMS` side data of `frame`.
///
/// C signature:
///
/// ```c
/// int ff_qp_table_extract(AVFrame *frame, int8_t **table, int *table_w,
///                         int *table_h, enum AVVideoEncParamsType *qscale_type);
/// ```
///
/// `*table` is always set to `None` first. On success (return 0) it is
/// `Some(table)` — possibly empty when `nb_mb == 0` — and the non-NULL
/// out-params receive `mb_w`, `mb_h` and the side data's
/// `enum AVVideoEncParamsType`. A frame without the side data returns 0
/// with `*table == None`. Invalid type / `nb_blocks` returns
/// `AVERROR_ENOSYS`; allocation failure returns `AVERROR_ENOMEM`.
///
/// # Panics
///
/// Never panics: the allocation failure path is modelled by
/// [`av_malloc`]'s `max_alloc_size` check.
pub fn ff_qp_table_extract(
    frame: &AVFrame,
    table: &mut Option<Vec<i8>>,
    table_w: Option<&mut i32>,
    table_h: Option<&mut i32>,
    qscale_type: Option<&mut i32>,
) -> i32 {
    *table = None;

    let Some(sd) = av_frame_get_side_data(frame, frame_side_data::VIDEO_ENC_PARAMS) else {
        return 0;
    };
    let Some(par) = av_video_enc_params_header(sd.data()) else {
        // C reads the struct without checking sd->size (UB on a truncated
        // payload); the safe port reports ENOSYS.
        return AVERROR_ENOSYS;
    };

    // C: unsigned int mb_h = (frame->height + 15) / 16; (signed arithmetic,
    // -fwrapv, truncation toward zero, then conversion to unsigned).
    let mb_h = (frame.height.wrapping_add(15) / 16) as u32;
    let mb_w = (frame.width.wrapping_add(15) / 16) as u32;
    let nb_mb = mb_h.wrapping_mul(mb_w);

    if (par.type_ != AV_VIDEO_ENC_PARAMS_MPEG2 && par.type_ != AV_VIDEO_ENC_PARAMS_H264)
        || (par.nb_blocks != 0 && par.nb_blocks != nb_mb)
    {
        return AVERROR_ENOSYS;
    }

    let Some(data) = av_malloc(nb_mb as usize) else {
        return AVERROR_ENOMEM;
    };
    if let Some(w) = table_w {
        *w = mb_w as i32;
    }
    if let Some(h) = table_h {
        *h = mb_h as i32;
    }
    if let Some(qt) = qscale_type {
        *qt = par.type_;
    }

    // C: *table = av_malloc(nb_mb); — publish the table before filling it
    // (the C loop cannot fail; the safe block accessor can, see below).
    let table_vec: Vec<i8> = data.into_iter().map(|b| b as i8).collect();
    *table = Some(table_vec);
    let Some(t) = table.as_mut() else {
        return 0;
    };

    if par.nb_blocks == 0 {
        // C: memset(*table, par->qp, nb_mb); — int -> unsigned char.
        let byte = par.qp as u8 as i8;
        for v in t.iter_mut() {
            *v = byte;
        }
        return 0;
    }

    for (block_idx, v) in t.iter_mut().enumerate() {
        let Some(b) = av_video_enc_params_block(sd.data(), block_idx as u32) else {
            // C would read out of bounds (UB); the safe port reports ENOSYS.
            return AVERROR_ENOSYS;
        };
        *v = par.qp.wrapping_add(b.delta_qp) as i8;
    }

    0
}

/// Rust-side convenience wrapper around [`ff_qp_table_extract`].
///
/// Returns `Ok(None)` when `frame` has no `VIDEO_ENC_PARAMS` side data,
/// `Ok(Some(table))` on success and `Err(av_error)` for the C return
/// codes (`AVERROR_ENOSYS` / `AVERROR_ENOMEM`).
///
/// # Errors
///
/// * `AVERROR_ENOSYS` when the side data's `enum AVVideoEncParamsType` is
///   not `MPEG2`/`H264`, when `nb_blocks` is neither 0 nor `nb_mb`, or
///   when the payload is too short to hold the block array.
/// * `AVERROR_ENOMEM` when `nb_mb > INT_MAX` (the `av_malloc`
///   `max_alloc_size` limit).
pub fn qp_table_extract(frame: &AVFrame) -> Result<Option<QpTable>, i32> {
    let mut table = None;
    let mut w = 0;
    let mut h = 0;
    let mut qscale_type = 0;
    let ret = ff_qp_table_extract(
        frame,
        &mut table,
        Some(&mut w),
        Some(&mut h),
        Some(&mut qscale_type),
    );
    if ret != 0 {
        return Err(ret);
    }
    Ok(table.map(|table| QpTable {
        table,
        w,
        h,
        qscale_type,
    }))
}
