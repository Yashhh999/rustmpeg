#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
//! `libavcodec/mpegutils.c` (FFmpeg release/9.1) — literal safe-Rust port.
//!
//! Covered (bit-exact integer math, identical to the C source):
//! * `add_mb()` (file-static upstream) — fills one [`AVMotionVector`].
//! * `ff_draw_horiz_band()` — horizontal-band callback dispatch.
//! * `ff_print_debug_info2()` — `AV_CODEC_EXPORT_DATA_MVS` motion-vector
//!   side data (`AVMotionVector[]`, exact 40-byte C layout) plus the
//!   `FF_DEBUG_QP` / `FF_DEBUG_MB_TYPE` text dump.
//!
//! Documented deviations (all forced by safe Rust / the crate's
//! `AVCodecContext` model, which has no function-pointer fields):
//! * `AVCodecContext.draw_horiz_band` and `AVCodecContext.hwaccel` are not
//!   modeled upstream of this crate; they are explicit parameters here
//!   (`draw_horiz_band: Option<F>`, `hwaccel: bool`).
//! * `motion_val[1] == None` (undefined behaviour in C, which would
//!   dereference NULL) skips that direction instead of crashing.
//! * `av_pix_fmt_desc_get()` returning `None` (C would dereference NULL)
//!   makes `ff_draw_horiz_band()` return early.
//! * Signed overflow uses `wrapping_*` (C `int` overflow is UB; FFmpeg is
//!   built with wrapping semantics in practice).
//! * [`AVMotionVector`] is serialized field-by-field into the exact C struct
//!   layout (native endian, 40 bytes) because the crate forbids `unsafe`
//!   transmutes. The C struct's padding bytes (offsets 14..16 and 34..40) are
//!   indeterminate in C (`add_mb` never writes them and `av_malloc_array`
//!   does not zero); the port zero-fills them, the canonical layout.
//! * `motion_scale == 0` (C: SIGFPE) panics on the integer division, exactly
//!   like the C build would trap; callers always pass `1 << (1 + quarter_sample)`.

use rustmpeg_codec_core::avcodec::{
    AV_CODEC_EXPORT_DATA_MVS, AVCodecContext, FF_DEBUG_MB_TYPE, FF_DEBUG_QP,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::mpegutils::{
    is_8x16, is_8x8, is_16x16, is_16x8, is_acpred, is_direct, is_gmc, is_intra, is_intra16x16,
    is_intra4x4, is_interlaced, is_pcm, is_skip, MB_TYPE_BACKWARD_MV, MB_TYPE_FORWARD_MV,
    MB_TYPE_L0, MB_TYPE_L1, PICT_FRAME,
};
use rustmpeg_util::frame::frame_side_data;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::{
    av_frame_new_side_data, av_get_picture_type_char, av_log, av_max_alloc_get, av_opt_get_int,
    av_pix_fmt_desc_get, AVBPrint, AVFrame, AV_LOG_DEBUG, AV_NUM_DATA_POINTERS,
    AV_BPRINT_SIZE_UNLIMITED,
};

/// `SLICE_FLAG_CODED_ORDER` (libavcodec/avcodec.h).
const SLICE_FLAG_CODED_ORDER: i64 = 0x0001;
/// `SLICE_FLAG_ALLOW_FIELD` (libavcodec/avcodec.h).
const SLICE_FLAG_ALLOW_FIELD: i64 = 0x0002;

/// `emms_c()` (libavutil/emms.h): empty on non-x86 / MMX-disabled builds.
#[inline(always)]
fn emms_c() {}

/// `AVMotionVector` (libavutil/motion_vector.h).
///
/// Field order and types mirror the C struct exactly. [`AVMotionVector::SIZE`]
/// is 40 (`align_of` 8) on x86-64; [`AVMotionVector::write_into`] emits the
/// exact C byte layout (native endian, zero-filled padding) so the
/// `AV_FRAME_DATA_MOTION_VECTORS` side data is byte-identical to a C build
/// that zero-initializes the buffer (the C padding itself is indeterminate).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVMotionVector {
    /// Where the current macroblock comes from; negative = past, positive =
    /// future (C: `int32_t source`).
    pub source: i32,
    /// Block width in pixels (C: `uint8_t w`).
    pub w: u8,
    /// Block height in pixels (C: `uint8_t h`).
    pub h: u8,
    /// Absolute source position, may be outside the frame (C: `int16_t`).
    pub src_x: i16,
    /// Absolute source position, may be outside the frame (C: `int16_t`).
    pub src_y: i16,
    /// Absolute destination position, may be outside the frame (C: `int16_t`).
    pub dst_x: i16,
    /// Absolute destination position, may be outside the frame (C: `int16_t`).
    pub dst_y: i16,
    /// Extra flag information, currently unused (C: `uint64_t flags`).
    pub flags: u64,
    /// Motion vector (C: `int32_t motion_x`).
    pub motion_x: i32,
    /// Motion vector (C: `int32_t motion_y`).
    pub motion_y: i32,
    /// `src = dst + motion / motion_scale` (C: `uint16_t motion_scale`).
    pub motion_scale: u16,
}

impl AVMotionVector {
    /// `sizeof(AVMotionVector)` on x86-64 (the C struct's alignment is 8).
    pub const SIZE: usize = 40;

    /// Serialize into the exact C struct layout. `out` must be at least
    /// [`Self::SIZE`] bytes (panics otherwise, a caller contract).
    pub fn write_into(&self, out: &mut [u8]) {
        out[0..4].copy_from_slice(&self.source.to_ne_bytes());
        out[4] = self.w;
        out[5] = self.h;
        out[6..8].copy_from_slice(&self.src_x.to_ne_bytes());
        out[8..10].copy_from_slice(&self.src_y.to_ne_bytes());
        out[10..12].copy_from_slice(&self.dst_x.to_ne_bytes());
        out[12..14].copy_from_slice(&self.dst_y.to_ne_bytes());
        out[14..16].fill(0);
        out[16..24].copy_from_slice(&self.flags.to_ne_bytes());
        out[24..28].copy_from_slice(&self.motion_x.to_ne_bytes());
        out[28..32].copy_from_slice(&self.motion_y.to_ne_bytes());
        out[32..34].copy_from_slice(&self.motion_scale.to_ne_bytes());
        out[34..40].fill(0);
    }

    /// Inverse of [`Self::write_into`] (oracle/test helper).
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is shorter than [`Self::SIZE`].
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            source: i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            w: bytes[4],
            h: bytes[5],
            src_x: i16::from_ne_bytes([bytes[6], bytes[7]]),
            src_y: i16::from_ne_bytes([bytes[8], bytes[9]]),
            dst_x: i16::from_ne_bytes([bytes[10], bytes[11]]),
            dst_y: i16::from_ne_bytes([bytes[12], bytes[13]]),
            flags: u64::from_ne_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            motion_x: i32::from_ne_bytes([
                bytes[24],
                bytes[25],
                bytes[26],
                bytes[27],
            ]),
            motion_y: i32::from_ne_bytes([
                bytes[28],
                bytes[29],
                bytes[30],
                bytes[31],
            ]),
            motion_scale: u16::from_ne_bytes([bytes[32], bytes[33]]),
        }
    }
}

/// `add_mb()` (file-static upstream): fill one `AVMotionVector`, return 1.
///
/// # Panics
///
/// Panics on `motion_scale == 0` (C traps with SIGFPE) and on
/// `motion_x == i32::MIN && motion_scale == -1` (C: signed overflow UB).
fn add_mb(
    mb: &mut AVMotionVector,
    mb_type: u32,
    dst_x: i32,
    dst_y: i32,
    motion_x: i32,
    motion_y: i32,
    motion_scale: i32,
    direction: i32,
) -> i32 {
    mb.w = if is_8x8(mb_type) || is_8x16(mb_type) {
        8
    } else {
        16
    };
    mb.h = if is_8x8(mb_type) || is_16x8(mb_type) {
        8
    } else {
        16
    };
    mb.motion_x = motion_x;
    mb.motion_y = motion_y;
    mb.motion_scale = motion_scale as u16;
    mb.dst_x = dst_x as i16;
    mb.dst_y = dst_y as i16;
    mb.src_x = dst_x.wrapping_add(motion_x / motion_scale) as i16;
    mb.src_y = dst_y.wrapping_add(motion_y / motion_scale) as i16;
    mb.source = if direction != 0 { 1 } else { -1 };
    mb.flags = 0; // XXX: does mb_type contain extra information that could be exported here?
    1
}

/// `HAS_MV_EXT(mb_type, dir, mb_type_mv_flags)`.
///
/// The C macro is `#define HAS_MV_EXT(mb_type, flags, dir) ((mb_type) & flags[(dir)])`
/// and every call site passes `(mb_type, <index>, mb_type_mv_flags)`, i.e. the
/// *index* is the second argument (`1[mb_type_mv_flags]` == `mb_type_mv_flags[1]`).
/// This helper takes the semantic order `(mb_type, dir, flags)`.
#[inline(always)]
fn has_mv_ext(mb_type: u32, dir: usize, mb_type_mv_flags: &[u32; 2]) -> bool {
    mb_type & mb_type_mv_flags[dir] != 0
}

/// `get_type_mv_char()` (file-static upstream).
fn get_type_mv_char(mb_type: u32, mb_type_mv_flags: &[u32; 2]) -> char {
    // Type & MV direction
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
    } else if !has_mv_ext(mb_type, 1, mb_type_mv_flags) {
        '>'
    } else if !has_mv_ext(mb_type, 0, mb_type_mv_flags) {
        '<'
    } else {
        debug_assert!(
            has_mv_ext(mb_type, 0, mb_type_mv_flags) && has_mv_ext(mb_type, 1, mb_type_mv_flags)
        );
        'X'
    }
}

/// `get_segmentation_char()` (file-static upstream).
fn get_segmentation_char(mb_type: u32) -> char {
    if is_8x8(mb_type) {
        '+'
    } else if is_16x8(mb_type) {
        '-'
    } else if is_8x16(mb_type) {
        '|'
    } else if is_intra(mb_type) || is_16x16(mb_type) {
        ' '
    } else {
        '?'
    }
}

/// `get_interlacement_char()` (file-static upstream).
fn get_interlacement_char(mb_type: u32) -> char {
    if is_interlaced(mb_type) {
        '='
    } else {
        ' '
    }
}

/// `ff_draw_horiz_band()` (libavcodec/mpegutils.c).
///
/// `draw_horiz_band` models `AVCodecContext.draw_horiz_band`
/// (`void (*)(AVCodecContext *s, const AVFrame *src, int offset[AV_NUM_DATA_POINTERS], int y, int type, int height)`),
/// which the crate's `AVCodecContext` does not carry as a field.
///
/// # Panics
///
/// Panics if the callback panics; never on the ported arithmetic (wrapping).
#[allow(clippy::too_many_arguments)]
pub fn ff_draw_horiz_band<F>(
    avctx: &AVCodecContext,
    cur: &AVFrame,
    last: Option<&AVFrame>,
    y: i32,
    h: i32,
    picture_structure: i32,
    first_field: i32,
    low_delay: i32,
    draw_horiz_band: Option<F>,
) where
    F: FnMut(&AVCodecContext, &AVFrame, [i32; AV_NUM_DATA_POINTERS], i32, i32, i32),
{
    let Some(mut draw_horiz_band) = draw_horiz_band else {
        return;
    };

    let field_pic = picture_structure != PICT_FRAME;
    let mut h = h;
    let mut y = y;

    if field_pic {
        h = h.wrapping_shl(1);
        y = y.wrapping_shl(1);
    }

    h = h.min(avctx.height().wrapping_sub(y));

    let slice_flags = av_opt_get_int(&avctx.opts, "slice_flags", 0).unwrap_or(0);
    if field_pic
        && first_field != 0
        && (slice_flags & SLICE_FLAG_ALLOW_FIELD) == 0
    {
        return;
    }

    let src: &AVFrame =
        if cur.pict_type == picture_type::B || low_delay != 0 || (slice_flags & SLICE_FLAG_CODED_ORDER) != 0
        {
            cur
        } else if let Some(last) = last {
            last
        } else {
            return;
        };

    let Some(desc) = av_pix_fmt_desc_get(avctx.pix_fmt()) else {
        return;
    };

    let mut offset = [0i32; AV_NUM_DATA_POINTERS];
    offset[0] = y.wrapping_mul(src.linesize[0]);
    offset[1] = y
        .wrapping_shr(desc.log2_chroma_h as u32)
        .wrapping_mul(src.linesize[1]);
    offset[2] = offset[1];
    // offset[3..AV_NUM_DATA_POINTERS] stay 0, like the C loop.

    emms_c();

    draw_horiz_band(avctx, src, offset, y, picture_structure, h);
}

/// `ff_print_debug_info2()` (libavcodec/mpegutils.c).
///
/// * `mbtype_table` / `qscale_table` model the C pointers (NULL == `None`).
///   `mbtype_table` must have `mb_stride * mb_height` entries and
///   `qscale_table` must be `Some` whenever `debug & FF_DEBUG_QP` is set
///   (C dereferences them unconditionally in that case).
/// * `motion_val[d]` is the direction-`d` MV sample plane
///   (`int16_t (*)[2]` upstream); `None` == NULL. `motion_val[0]` gates the
///   MVS export exactly like C; a `None` direction is skipped (C would
///   dereference NULL).
/// * `hwaccel` models `AVCodecContext.hwaccel` (not a field of the crate's
///   `AVCodecContext`): pass `true` when a hardware accelerator is active.
///
/// # Panics
///
/// Panics on out-of-range table indices (C: out-of-bounds read, UB) and when
/// `debug & FF_DEBUG_QP` is set but `qscale_table` is `None`.
#[allow(clippy::too_many_arguments)]
pub fn ff_print_debug_info2(
    avctx: &AVCodecContext,
    pict: &mut AVFrame,
    mbtype_table: Option<&[u32]>,
    qscale_table: Option<&[i8]>,
    motion_val: [Option<&[[i16; 2]]>; 2],
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    quarter_sample: i32,
    hwaccel: bool,
) {
    let is_h264 = avctx.codec_id == AV_CODEC_ID_H264;
    let mb_type_mv_flags: [u32; 2] = if is_h264 {
        [MB_TYPE_L0, MB_TYPE_L1]
    } else {
        [MB_TYPE_FORWARD_MV, MB_TYPE_BACKWARD_MV]
    };

    let export_side_data = av_opt_get_int(&avctx.opts, "export_side_data", 0).unwrap_or(0);
    if (export_side_data & AV_CODEC_EXPORT_DATA_MVS) != 0 {
        if let (Some(mbtype), Some(_mv0)) = (mbtype_table, motion_val[0]) {
            let shift = 1 + quarter_sample;
            let scale = 1i32.wrapping_shl(shift as u32);
            let mv_sample_log2 = if is_h264 { 2 } else { 1 };
            let mv_stride =
                mb_width.wrapping_shl(mv_sample_log2 as u32) + if is_h264 { 0 } else { 1 };
            let mut mbcount: i32 = 0;

            /* size is width * height * 2 * 4 where 2 is for directions and 4 is
             * for the maximum number of MB (4 MB in case of IS_8x8) */
            // av_malloc_array(mb_width * mb_height, 2 * 4 * sizeof(AVMotionVector));
            // The C product is `int` (UB on overflow); i64 here is the safe
            // superset, and the max_alloc_size policy is replicated. The
            // buffer holds 2 * 4 = 8 AVMotionVector entries per MB.
            let nmemb = i64::from(mb_width) * i64::from(mb_height);
            let alloc_ok = nmemb >= 0
                && (nmemb as u64)
                    .checked_mul((2 * 4 * AVMotionVector::SIZE) as u64)
                    .is_some_and(|n| n <= av_max_alloc_get() as u64);
            if !alloc_ok {
                return;
            }
            let mut mvs = vec![AVMotionVector::default(); nmemb as usize * (2 * 4)];

            for mb_y in 0..mb_height {
                for mb_x in 0..mb_width {
                    let mb_type = mbtype[mb_x.wrapping_add(mb_y.wrapping_mul(mb_stride)) as usize];
                    for direction in 0..2i32 {
                        if !has_mv_ext(mb_type, direction as usize, &mb_type_mv_flags) {
                            continue;
                        }
                        let Some(plane) = motion_val[direction as usize] else {
                            continue;
                        };
                        if is_8x8(mb_type) {
                            for i in 0..4 {
                                let sx = mb_x
                                    .wrapping_mul(16)
                                    .wrapping_add(4)
                                    .wrapping_add(8 * (i & 1));
                                let sy = mb_y
                                    .wrapping_mul(16)
                                    .wrapping_add(4)
                                    .wrapping_add(8 * (i >> 1));
                                let xy = (mb_x
                                    .wrapping_mul(2)
                                    .wrapping_add(i & 1)
                                    .wrapping_add(
                                        mb_y.wrapping_mul(2)
                                            .wrapping_add(i >> 1)
                                            .wrapping_mul(mv_stride),
                                    ))
                                .wrapping_shl((mv_sample_log2 - 1) as u32);
                                let mx = i32::from(plane[xy as usize][0]);
                                let my = i32::from(plane[xy as usize][1]);
                                let mb = &mut mvs[mbcount as usize];
                                mbcount = mbcount
                                    .wrapping_add(add_mb(mb, mb_type, sx, sy, mx, my, scale, direction));
                            }
                        } else if is_16x8(mb_type) {
                            for i in 0..2 {
                                let sx = mb_x.wrapping_mul(16).wrapping_add(8);
                                let sy = mb_y
                                    .wrapping_mul(16)
                                    .wrapping_add(4)
                                    .wrapping_add(8 * i);
                                let xy = (mb_x.wrapping_mul(2).wrapping_add(
                                    mb_y.wrapping_mul(2)
                                        .wrapping_add(i)
                                        .wrapping_mul(mv_stride),
                                ))
                                .wrapping_shl((mv_sample_log2 - 1) as u32);
                                let mx = i32::from(plane[xy as usize][0]);
                                let mut my = i32::from(plane[xy as usize][1]);

                                if is_interlaced(mb_type) {
                                    my = my.wrapping_mul(2);
                                }

                                let mb = &mut mvs[mbcount as usize];
                                mbcount = mbcount
                                    .wrapping_add(add_mb(mb, mb_type, sx, sy, mx, my, scale, direction));
                            }
                        } else if is_8x16(mb_type) {
                            for i in 0..2 {
                                let sx = mb_x
                                    .wrapping_mul(16)
                                    .wrapping_add(4)
                                    .wrapping_add(8 * i);
                                let sy = mb_y.wrapping_mul(16).wrapping_add(8);
                                let xy = (mb_x
                                    .wrapping_mul(2)
                                    .wrapping_add(i)
                                    .wrapping_add(mb_y.wrapping_mul(2).wrapping_mul(mv_stride)))
                                .wrapping_shl((mv_sample_log2 - 1) as u32);
                                let mx = i32::from(plane[xy as usize][0]);
                                let mut my = i32::from(plane[xy as usize][1]);

                                if is_interlaced(mb_type) {
                                    my = my.wrapping_mul(2);
                                }

                                let mb = &mut mvs[mbcount as usize];
                                mbcount = mbcount
                                    .wrapping_add(add_mb(mb, mb_type, sx, sy, mx, my, scale, direction));
                            }
                        } else {
                            let sx = mb_x.wrapping_mul(16).wrapping_add(8);
                            let sy = mb_y.wrapping_mul(16).wrapping_add(8);
                            let xy = mb_x
                                .wrapping_add(mb_y.wrapping_mul(mv_stride))
                                .wrapping_shl(mv_sample_log2 as u32);
                            let mx = i32::from(plane[xy as usize][0]);
                            let my = i32::from(plane[xy as usize][1]);
                            let mb = &mut mvs[mbcount as usize];
                            mbcount = mbcount
                                .wrapping_add(add_mb(mb, mb_type, sx, sy, mx, my, scale, direction));
                        }
                    }
                }
            }

            if mbcount != 0 {
                // C: avctx->frame_num (int64_t); the crate's AVCodecContext
                // keeps it in the "frame_number" AVOption slot.
                let frame_num = av_opt_get_int(&avctx.opts, "frame_number", 0).unwrap_or(0);
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_DEBUG,
                    &format!("Adding {mbcount} MVs info to frame {frame_num}\n"),
                );
                let size = mbcount as usize * AVMotionVector::SIZE;
                let Some(sd) =
                    av_frame_new_side_data(pict, frame_side_data::MOTION_VECTORS, size)
                else {
                    return;
                };
                let buf = sd.buf.as_mut_slice();
                for (i, mv) in mvs.iter().take(mbcount as usize).enumerate() {
                    mv.write_into(&mut buf[i * AVMotionVector::SIZE..(i + 1) * AVMotionVector::SIZE]);
                }
            }
        }
    }

    /* TODO: export all the following to make them accessible for users (and filters) */
    if hwaccel {
        return;
    }
    let Some(mbtype) = mbtype_table else {
        return;
    };

    let debug = av_opt_get_int(&avctx.opts, "debug", 0).unwrap_or(0);
    if debug & (FF_DEBUG_QP | FF_DEBUG_MB_TYPE) != 0 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            &format!(
                "New frame, type: {}\n",
                av_get_picture_type_char(pict.pict_type)
            ),
        );

        let mut margin_left: i32 = 2;
        let mut n = mb_width.wrapping_shl(4);
        while {
            n /= 10;
            n != 0
        } {
            margin_left += 1;
        }

        let mut buf = AVBPrint::default();
        buf.av_bprint_init(1, AV_BPRINT_SIZE_UNLIMITED);
        buf.av_bprint_chars(b' ', margin_left as u32);

        let mut n = 0i32;
        if debug & FF_DEBUG_QP != 0 {
            n += 2;
        }
        if debug & FF_DEBUG_MB_TYPE != 0 {
            n += 3;
        }
        let x_step = if mb_width.wrapping_mul(16) > 999 {
            8
        } else {
            4
        };
        let mut x = 0i32;
        while x < mb_width {
            buf.av_bprintf(format_args!(
                "{:<width$}",
                x.wrapping_shl(4),
                width = n.wrapping_mul(x_step) as usize
            ));
            x += x_step;
        }

        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            &format!("{}\n", buf.to_string_lossy()),
        );

        let mut y = 0i32;
        while y < mb_height {
            buf.av_bprint_clear();
            let mut x = 0i32;
            while x < mb_width {
                if x == 0 {
                    buf.av_bprintf(format_args!(
                        "{:>width$} ",
                        y.wrapping_shl(4),
                        width = (margin_left - 1) as usize
                    ));
                }
                if debug & FF_DEBUG_QP != 0 {
                    let q = qscale_table.expect("qscale_table must be set when FF_DEBUG_QP is enabled")
                        [(x + y.wrapping_mul(mb_stride)) as usize];
                    buf.av_bprintf(format_args!("{:2}", q));
                }
                if debug & FF_DEBUG_MB_TYPE != 0 {
                    let mb_type = mbtype[(x + y.wrapping_mul(mb_stride)) as usize];

                    buf.av_bprintf(format_args!(
                        "{}{}{}",
                        get_type_mv_char(mb_type, &mb_type_mv_flags),
                        get_segmentation_char(mb_type),
                        get_interlacement_char(mb_type)
                    ));
                }
                x += 1;
            }

            av_log(
                Some(&avctx.opts),
                AV_LOG_DEBUG,
                &format!("{}\n", buf.to_string_lossy()),
            );
            y += 1;
        }
        buf.av_bprint_finalize(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::mpegutils::{
        MB_TYPE_16X16, MB_TYPE_16X8, MB_TYPE_8X16, MB_TYPE_8X8, MB_TYPE_ACPRED, MB_TYPE_BIDIR_MV,
        MB_TYPE_DIRECT2, MB_TYPE_GMC, MB_TYPE_INTRA16x16, MB_TYPE_INTRA4x4, MB_TYPE_INTRA_PCM,
        MB_TYPE_INTERLACED, MB_TYPE_L0L1, MB_TYPE_SKIP,
    };

    fn hexstr(b: &[u8]) -> String {
        let mut s = String::with_capacity(b.len() * 2);
        for &x in b {
            s.push_str(&format!("{x:02x}"));
        }
        s
    }

    #[test]
    fn av_motion_vector_c_layout() {
        // offsetof/sizeof of the C struct (verified against the release/9.1
        // headers with a C program): 40 bytes, align 8, fields at
        // 0/4/5/6/8/10/12/16/24/28/32, padding zeroed.
        let mv = AVMotionVector {
            source: -1,
            w: 8,
            h: 16,
            src_x: -3,
            src_y: 4,
            dst_x: 5,
            dst_y: -6,
            flags: 0,
            motion_x: 100,
            motion_y: -200,
            motion_scale: 4,
        };
        let mut buf = [0u8; AVMotionVector::SIZE];
        mv.write_into(&mut buf);
        assert_eq!(
            hexstr(&buf),
            "ffffffff0810fdff04000500faff000000000000000000006400000038ffffff0400000000000000"
        );
        assert_eq!(AVMotionVector::from_bytes(&buf), mv);
        assert_eq!(AVMotionVector::SIZE, 40);
    }

    #[test]
    fn add_mb_block_sizes_and_source() {
        let mut mb = AVMotionVector::default();
        // 16x16: neither 8x8 nor 8x16/16x8 -> 16x16.
        assert_eq!(add_mb(&mut mb, MB_TYPE_FORWARD_MV, 16, 32, 4, -8, 2, 0), 1);
        assert_eq!((mb.w, mb.h), (16, 16));
        assert_eq!((mb.src_x, mb.src_y), (18, 28));
        assert_eq!((mb.dst_x, mb.dst_y), (16, 32));
        assert_eq!((mb.motion_x, mb.motion_y), (4, -8));
        assert_eq!(mb.motion_scale, 2);
        assert_eq!(mb.source, -1);
        assert_eq!(mb.flags, 0);

        // 8x8.
        add_mb(&mut mb, MB_TYPE_8X8 | MB_TYPE_BACKWARD_MV, 0, 0, -4, 6, 4, 1);
        assert_eq!((mb.w, mb.h), (8, 8));
        assert_eq!((mb.src_x, mb.src_y), (-1, 1));
        assert_eq!(mb.source, 1);

        // 16x8: h = 8, w = 16.
        add_mb(&mut mb, MB_TYPE_16X8 | MB_TYPE_FORWARD_MV, 0, 0, 0, 0, 1, 0);
        assert_eq!((mb.w, mb.h), (16, 8));

        // 8x16: w = 8, h = 16.
        add_mb(&mut mb, MB_TYPE_8X16 | MB_TYPE_FORWARD_MV, 0, 0, 0, 0, 1, 0);
        assert_eq!((mb.w, mb.h), (8, 16));

        // Truncation to the C field widths (int -> int16_t / uint16_t).
        add_mb(&mut mb, MB_TYPE_FORWARD_MV, 40000, -40000, 70000, -70000, 1, 0);
        assert_eq!(mb.dst_x, 40000i32 as i16);
        assert_eq!(mb.dst_y, (-40000i32) as i16);
        assert_eq!(mb.src_x, (40000i32 + 70000i32) as i16);
        assert_eq!(mb.src_y, (-40000i32 - 70000i32) as i16);
        assert_eq!(mb.motion_scale, 1u16);
    }

    #[test]
    fn type_mv_chars() {
        let mpeg = [MB_TYPE_FORWARD_MV, MB_TYPE_BACKWARD_MV];
        let h264 = [MB_TYPE_L0, MB_TYPE_L1];
        let cases: &[(u32, char)] = &[
            (MB_TYPE_INTRA_PCM, 'P'),
            (MB_TYPE_ACPRED, 'A'),
            (MB_TYPE_INTRA4x4, 'i'),
            (MB_TYPE_INTRA16x16, 'I'),
            (MB_TYPE_DIRECT2 | MB_TYPE_SKIP, 'd'),
            (MB_TYPE_DIRECT2, 'D'),
            (MB_TYPE_GMC | MB_TYPE_SKIP, 'g'),
            (MB_TYPE_GMC, 'G'),
            (MB_TYPE_SKIP, 'S'),
            (0, '>'),
            (MB_TYPE_BACKWARD_MV, '<'),
            (MB_TYPE_FORWARD_MV, '>'),
            (MB_TYPE_BIDIR_MV, 'X'),
        ];
        for &(t, want) in cases {
            assert_eq!(get_type_mv_char(t, &mpeg), want, "mpeg mb_type {t:x}");
        }
        // H.264 L0/L1 flags: L0-only -> '>' (no L1), L1-only -> '<' (no L0).
        assert_eq!(get_type_mv_char(MB_TYPE_L0, &h264), '>');
        assert_eq!(get_type_mv_char(MB_TYPE_L1, &h264), '<');
        assert_eq!(get_type_mv_char(MB_TYPE_L0L1, &h264), 'X');
        assert_eq!(get_type_mv_char(0, &h264), '>');
    }

    #[test]
    fn segmentation_and_interlacement_chars() {
        assert_eq!(get_segmentation_char(MB_TYPE_8X8), '+');
        assert_eq!(get_segmentation_char(MB_TYPE_16X8), '-');
        assert_eq!(get_segmentation_char(MB_TYPE_8X16), '|');
        assert_eq!(get_segmentation_char(MB_TYPE_INTRA4x4), ' ');
        assert_eq!(get_segmentation_char(MB_TYPE_INTRA16x16), ' ');
        assert_eq!(get_segmentation_char(MB_TYPE_INTRA_PCM), ' ');
        assert_eq!(get_segmentation_char(MB_TYPE_16X16), ' ');
        assert_eq!(get_segmentation_char(MB_TYPE_FORWARD_MV), '?');
        assert_eq!(get_segmentation_char(0), '?');
        assert_eq!(get_interlacement_char(MB_TYPE_INTERLACED), '=');
        assert_eq!(get_interlacement_char(0), ' ');
    }

    #[test]
    fn has_mv_ext_semantics() {
        let flags = [MB_TYPE_FORWARD_MV, MB_TYPE_BACKWARD_MV];
        assert!(has_mv_ext(MB_TYPE_FORWARD_MV, 0, &flags));
        assert!(!has_mv_ext(MB_TYPE_FORWARD_MV, 1, &flags));
        assert!(!has_mv_ext(MB_TYPE_BACKWARD_MV, 0, &flags));
        assert!(has_mv_ext(MB_TYPE_BACKWARD_MV, 1, &flags));
        assert!(!has_mv_ext(0, 0, &flags));
    }

    #[test]
    fn av_motion_vector_roundtrip_zero() {
        let mv = AVMotionVector::default();
        let mut buf = [0u8; AVMotionVector::SIZE];
        mv.write_into(&mut buf);
        assert_eq!(hexstr(&buf), "00".repeat(AVMotionVector::SIZE));
        assert_eq!(AVMotionVector::from_bytes(&buf), mv);
    }
}
