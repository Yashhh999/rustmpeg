//! RV20 encoder — literal port of `libavcodec/rv20enc.c` (FFmpeg release/9.1).
//!
//! # Provenance
//!
//! * `libavcodec/rv20enc.c` (release/9.1) — the RV20 picture-header writer and
//!   the `const FFCodec ff_rv20_encoder` descriptor.
//! * `libavcodec/rv20enc.h` — the only declaration
//!   (`ff_rv20_encode_picture_header`).
//! * `libavcodec/ituh263enc.c` — `ff_h263_encode_mba`, which `rv20enc.c`
//!   calls (ported inline, see below).
//! * `libavcodec/h263data.c` — `ff_mba_max` / `ff_mba_length` (re-exported by
//!   [`crate::h263_tables`] as `MBA_MAX` / `MBA_LENGTH`) and
//!   `ff_aic_dc_scale_table` (`AIC_DC_SCALE_TABLE`).
//! * `libavcodec/mpegvideodata.c` — `ff_mpeg1_dc_scale_table`
//!   (`MPEG1_DC_SCALE_TABLE`, re-exported by [`crate::h263_tables`]).
//!
//! # Coverage
//!
//! Every symbol defined in `rv20enc.c` is ported:
//!
//! * [`ff_rv20_encode_picture_header`] — the RV20 picture-header writer.
//! * [`FF_RV20_ENCODER_NAME`] & friends — the `const FFCodec ff_rv20_encoder`
//!   descriptor, ported as data (field-by-field constants; the crate's live
//!   codec registry lives in [`crate::allcodecs`]).
//! * [`ff_h263_encode_mba`] — the `ituh263enc.c` helper the header calls,
//!   ported inline because the crate's `mpegvideo_enc` copy is a stale VLC
//!   variant (see #Traps) and is private.
//!
//! # Mapping onto the local model
//!
//! * The generic DCT/H.263 encoder core (`libavcodec/mpegvideo_enc.c`) is
//!   ported in [`crate::mpegvideo_enc`]; this module is the codec-specific
//!   layer on top of it, exactly like upstream.  `MPVMainEncContext` /
//!   `MPVEncContext` / [`Pb`] are the local mirrors of the C structs.
//! * `put_bits_assume_flushed` is a debug assertion in C; the local `Pb`
//!   models it as [`Pb::assume_flushed`].
//! * `av_assert1` becomes `debug_assert!` (project convention; upstream
//!   compiles it out at `ASSERT_LEVEL == 0`).
//! * The `FFCodec` descriptor is not a live object in this crate: the codec
//!   registry lives in [`crate::allcodecs`].  The descriptor is therefore
//!   ported as named constants mirroring the C initializer field by field.
//!   `.init` / `.encode` / `.close` are the generic
//!   [`crate::mpegvideo_enc::ff_mpv_encode_init`] /
//!   [`crate::mpegvideo_enc::ff_mpv_encode_picture`] /
//!   [`crate::mpegvideo_enc::ff_mpv_encode_end`] — RV20 has no codec-specific
//!   init (unlike RV10, whose `rv10_encode_init` validates the dimensions).
//!
//! # Documented limits
//!
//! * **No end-to-end RV20 encoder yet.**  `rv20enc.c` only writes the picture
//!   header; the macroblock writer (`h263_encode_mb`, `ituh263enc.c`) and the
//!   block writer (`h263_encode_block`) are other translation units and are
//!   not ported ([`crate::ituh263enc`] is an empty stub).  The generic core
//!   (`crate::mpegvideo_enc::ff_mpv_encode_picture`) therefore still returns
//!   `AVERROR_PATCHWELCOME` when `encode_picture_header` is unset and panics
//!   on the unset `encode_mb` callback.  This module ports exactly what
//!   `rv20enc.c` contains; wiring a full `Encoder` trait object is future
//!   work once `ituh263enc.c` lands.
//! * The `ff_rv20_encoder.p.priv_class` (`&ff_mpv_enc_class`) AVClass is not
//!   modeled (the local `AVCodec` has no `priv_class`); the mpegvideo-private
//!   options are mirrored by `crate::mpegvideo_enc::Avctx`.
//! * `ff_rv20_encoder.priv_data_size` is the *local* mirror's
//!   `size_of::<MPVMainEncContext>()`, not the C ABI `sizeof` (the Rust
//!   struct layout differs; the value is only used for allocation upstream).
//! * SIMD DSP overrides are not ported (they belong to `rustmpeg-simd`); the
//!   header writer is pure scalar bit output and has no SIMD path.
//!
//! # Traps
//!
//! * **`ff_h263_encode_mba` is the release/9.1 fixed-length form**, not the
//!   H.263 MBA VLC.  It selects `i` from `ff_mba_max[]` by
//!   `mb_num - 1 <= ff_mba_max[i]` and writes `mb_pos = mb_x + mb_width*mb_y`
//!   in `ff_mba_length[i]` bits (6..14).  For the common 64x48 case
//!   (`mb_num == 12`) that is a 6-bit zero field.  The private
//!   `ff_h263_encode_mba` in `crate::mpegvideo_enc` is a stale port of an
//!   ancient VLC variant (mba1/mba2 prefix codes) and is **not** used here;
//!   using it would emit 0 bits for `mb_pos == 0` and corrupt every header.
//! * `put_bits(&s->pb, 2, s->c.pict_type)` writes the raw `AVPictureType`
//!   (I=1, P=2, B=3) — the decoder maps it through
//!   `pict_types[] = {I, I, P, B}`, so value 0 decodes as I (the "hmm ..."
//!   entry).  The encoder never emits 0.
//! * `put_sbits(&s->pb, 8, s->picture_number)` writes the low 8 bits of the
//!   *signed* picture number (upstream FIXME: "wrong, but correct is not
//!   known").  The RV20 decoder (minor version <= 1, e.g. the `0x20103001`
//!   sub_id the RM muxer writes) reads these 8 bits as `seq << 7`; for minor
//!   >= 2 it would read a 1-bit loop-filter flag + 13-bit seq, so the ffmpeg
//!   encoder is only compatible with minor <= 1 streams.
//! * The header is 23 bits for `mb_num <= 48`: 2 (pict_type) + 1 (reserved) +
//!   5 (qscale) + 8 (picture_number) + `ff_mba_length[i]` (MBA) + 1
//!   (no_rounding).  `mb_x`/`mb_y` are reset to 0 *before* the MBA write, so
//!   the MBA field is **always value 0** (a zero field of `ff_mba_length[i]`
//!   bits); only its *width* depends on `mb_num`.  `ff_h263_encode_mba`
//!   itself (tested directly) does encode a non-zero `mb_pos`.
//! * Side effects: `h263_aic` is set to `pict_type == I`, and
//!   `y_dc_scale_table`/`c_dc_scale_table` are repointed to
//!   `ff_aic_dc_scale_table` (I) or `ff_mpeg1_dc_scale_table` (P/B) — the
//!   same selection the RV20 decoder makes.
//! * The `av_assert1`s (`f_code == 1`, `!me.unrestricted_mv`,
//!   `!alt_inter_vlc`, `!umvplus`, `modified_quant == 1`, `loop_filter == 1`)
//!   hold for every RV20 context because `ff_mpv_encode_init`'s
//!   `AV_CODEC_ID_RV20` arm sets `modified_quant = h263_aic = loop_filter = 1`
//!   and `me.unrestricted_mv = 0`.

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
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::must_use_candidate
)]

use crate::h263_tables::{AIC_DC_SCALE_TABLE, MBA_LENGTH, MBA_MAX, MPEG1_DC_SCALE_TABLE};
use crate::mpegvideo_enc::{MPVEncContext, MPVMainEncContext};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RV20};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

/// `AV_PICTURE_TYPE_I` (h263_tables.rs / avcodec.h).
const AV_PICTURE_TYPE_I: i32 = 1;

/// `AV_CODEC_CAP_DR1` (libavcodec/codec.h).
const AV_CODEC_CAP_DR1: i32 = 1 << 1;
/// `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE` (libavcodec/codec.h).
const AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE: i32 = 1 << 20;
/// `AVCOL_RANGE_MPEG` (libavutil/pixfmt.h).
const AVCOL_RANGE_MPEG: u32 = 1;
/// `FF_CODEC_CAP_INIT_CLEANUP` (libavcodec/codec_internal.h).
const FF_CODEC_CAP_INIT_CLEANUP: u32 = 1 << 1;

/// `ff_rv20_encode_picture_header` (libavcodec/rv20enc.c).
///
/// Writes the 23-bit (for `mb_num <= 48`) RV20 picture header and selects the
/// per-picture DC scale tables.  Returns 0 (the C function always returns 0;
/// the `av_assert1`s are debug-only).
pub fn ff_rv20_encode_picture_header(m: &mut MPVMainEncContext) -> i32 {
    let s = &mut m.s;

    s.pb.assume_flushed();

    // C implicit int -> unsigned int conversion for put_bits' value argument.
    s.pb.put_bits(2, s.c.pict_type as u32 as u64); // I 0 vs. 1 ?
    s.pb.put_bits(1, 0); // unknown bit
    s.pb.put_bits(5, s.c.qscale as u32 as u64);

    s.pb.put_sbits(8, s.picture_number); // FIXME wrong, but correct is not known
    s.c.mb_x = 0;
    s.c.mb_y = 0;
    ff_h263_encode_mba(s);

    s.pb.put_bits(1, s.c.no_rounding as u32 as u64);

    debug_assert_eq!(s.f_code, 1);
    debug_assert_eq!(s.me.unrestricted_mv, 0);
    debug_assert_eq!(s.alt_inter_vlc, 0);
    debug_assert_eq!(s.umvplus, 0);
    debug_assert_eq!(s.modified_quant, 1);
    debug_assert_eq!(s.loop_filter, 1);

    s.c.h263_aic = i32::from(s.c.pict_type == AV_PICTURE_TYPE_I);
    if s.c.h263_aic != 0 {
        s.c.y_dc_scale_table = &AIC_DC_SCALE_TABLE;
        s.c.c_dc_scale_table = &AIC_DC_SCALE_TABLE;
    } else {
        s.c.y_dc_scale_table = &MPEG1_DC_SCALE_TABLE;
        s.c.c_dc_scale_table = &MPEG1_DC_SCALE_TABLE;
    }
    0
}

/// `ff_h263_encode_mba` (libavcodec/ituh263enc.c, release/9.1).
///
/// The release/9.1 form is a *fixed-length* field, not the H.263 MBA VLC:
/// pick the first `i` with `mb_num - 1 <= ff_mba_max[i]` and write
/// `mb_pos = mb_x + mb_width * mb_y` in `ff_mba_length[i]` bits.  Ported
/// inline because the private copy in `crate::mpegvideo_enc` is a stale VLC
/// variant (see the module-level #Traps).
pub fn ff_h263_encode_mba(s: &mut MPVEncContext) {
    let mut i = 0usize;
    while i < 6 {
        if s.c.mb_num - 1 <= MBA_MAX[i] as i32 {
            break;
        }
        i += 1;
    }
    let mb_pos = s
        .c
        .mb_x
        .wrapping_add(s.c.mb_width.wrapping_mul(s.c.mb_y));
    s.pb.put_bits(MBA_LENGTH[i] as i32, mb_pos as u32 as u64);
}

// ---------------------------------------------------------------------------
// FFCodec descriptor (libavcodec/rv20enc.c) — ported as data
// ---------------------------------------------------------------------------
//
// C:
//   const FFCodec ff_rv20_encoder = {
//       .p.name         = "rv20",
//       CODEC_LONG_NAME("RealVideo 2.0"),
//       .p.type         = AVMEDIA_TYPE_VIDEO,
//       .p.id           = AV_CODEC_ID_RV20,
//       .p.priv_class   = &ff_mpv_enc_class,
//       .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
//       .priv_data_size = sizeof(MPVMainEncContext),
//       .init           = ff_mpv_encode_init,
//       FF_CODEC_ENCODE_CB(ff_mpv_encode_picture),
//       .close          = ff_mpv_encode_end,
//       .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
//       CODEC_PIXFMTS(AV_PIX_FMT_YUV420P),
//       .color_ranges   = AVCOL_RANGE_MPEG,
//   };

/// `ff_rv20_encoder.p.name`.
pub const FF_RV20_ENCODER_NAME: &str = "rv20";
/// `CODEC_LONG_NAME("RealVideo 2.0")` (non-`CONFIG_SMALL` build).
pub const FF_RV20_ENCODER_LONG_NAME: &str = "RealVideo 2.0";
/// `ff_rv20_encoder.p.type`.
pub const FF_RV20_ENCODER_MEDIA_TYPE: i32 = AVMEDIA_TYPE_VIDEO;
/// `ff_rv20_encoder.p.id`.
pub const FF_RV20_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_RV20;
/// `ff_rv20_encoder.p.capabilities`.
pub const FF_RV20_ENCODER_CAPABILITIES: i32 = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;
/// `ff_rv20_encoder.priv_data_size` — the *local* mirror's size, see the
/// module-level #Documented limits.
pub const FF_RV20_ENCODER_PRIV_DATA_SIZE: usize = core::mem::size_of::<MPVMainEncContext>();
/// `ff_rv20_encoder.caps_internal` = `FF_CODEC_CAP_INIT_CLEANUP`.
pub const FF_RV20_ENCODER_CAPS_INTERNAL: u32 = FF_CODEC_CAP_INIT_CLEANUP;
/// `CODEC_PIXFMTS(AV_PIX_FMT_YUV420P)`.
pub const FF_RV20_ENCODER_PIX_FMT: i32 = AV_PIX_FMT_YUV420P;
/// `ff_rv20_encoder.color_ranges` = `AVCOL_RANGE_MPEG`.
pub const FF_RV20_ENCODER_COLOR_RANGES: u32 = AVCOL_RANGE_MPEG;

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpegvideo_enc::Pb;

    /// A context shaped exactly like `ff_mpv_encode_init`'s
    /// `AV_CODEC_ID_RV20` arm leaves it (64x48, 4x3 MBs).
    fn rv20_ctx() -> MPVMainEncContext {
        let mut m = MPVMainEncContext::default();
        let s = &mut m.s;
        s.c.codec_id = AV_CODEC_ID_RV20;
        s.c.width = 64;
        s.c.height = 48;
        s.c.mb_width = 4;
        s.c.mb_height = 3;
        s.c.mb_num = 12;
        s.c.out_format = 2; // FMT_H263 (mpegvideo.h)
        s.c.low_delay = 1;
        s.f_code = 1;
        s.modified_quant = 1;
        s.loop_filter = 1;
        s.me.unrestricted_mv = 0;
        s.alt_inter_vlc = 0;
        s.umvplus = 0;
        s.pb = Pb::with_size(64);
        m
    }

    /// Flush and return the written bytes.
    fn bytes(m: &mut MPVMainEncContext) -> Vec<u8> {
        m.s.pb.flush_put_bits();
        m.s.pb.output().to_vec()
    }

    fn header(m: &mut MPVMainEncContext) -> i32 {
        ff_rv20_encode_picture_header(m)
    }

    #[test]
    fn rv20_header_i_frame_64x48() {
        // Oracle: ffmpeg 9.1 rv20 encoder, 64x48, first (I) frame, qscale 3.
        let mut m = rv20_ctx();
        m.s.c.pict_type = 1;
        m.s.c.qscale = 3;
        m.s.picture_number = 0;
        m.s.c.no_rounding = 0;
        assert_eq!(header(&mut m), 0);
        assert_eq!(m.s.pb.put_bits_count(), 23);
        assert_eq!(bytes(&mut m), vec![0x43, 0x00, 0x00]);
        // Side effects.
        assert_eq!(m.s.c.h263_aic, 1);
        // Compare contents, not pointer identity: `&CONST` is const-promoted
        // and the compiler is free to materialise distinct statics.
        assert_eq!(*m.s.c.y_dc_scale_table, AIC_DC_SCALE_TABLE);
        assert_eq!(*m.s.c.c_dc_scale_table, AIC_DC_SCALE_TABLE);
        assert_eq!((m.s.c.mb_x, m.s.c.mb_y), (0, 0));
    }

    #[test]
    fn rv20_header_p_frame_64x48() {
        // Oracle: ffmpeg 9.1 rv20 encoder, 64x48, second (P) frame, qscale 2.
        let mut m = rv20_ctx();
        m.s.c.pict_type = 2;
        m.s.c.qscale = 2;
        m.s.picture_number = 1;
        m.s.c.no_rounding = 0;
        assert_eq!(header(&mut m), 0);
        assert_eq!(m.s.pb.put_bits_count(), 23);
        assert_eq!(bytes(&mut m), vec![0x82, 0x01, 0x00]);
        assert_eq!(m.s.c.h263_aic, 0);
        assert_eq!(*m.s.c.y_dc_scale_table, MPEG1_DC_SCALE_TABLE);
        assert_eq!(*m.s.c.c_dc_scale_table, MPEG1_DC_SCALE_TABLE);
    }

    #[test]
    fn rv20_header_pict_type_zero() {
        // The raw 2-bit pict_type is written verbatim; the decoder maps 0
        // through pict_types[] = {I, I, P, B} (the "hmm ..." entry), so 0
        // decodes as I but the encoder-side h263_aic flag is 0 (P/B path).
        let mut m = rv20_ctx();
        m.s.c.pict_type = 0;
        m.s.c.qscale = 3;
        m.s.picture_number = 0;
        m.s.c.no_rounding = 0;
        assert_eq!(header(&mut m), 0);
        assert_eq!(m.s.pb.put_bits_count(), 23);
        // 00 0 00011 00000000 000000 0 -> 0x03 0x00 0x00
        assert_eq!(bytes(&mut m), vec![0x03, 0x00, 0x00]);
        assert_eq!(m.s.c.h263_aic, 0);
        assert_eq!(*m.s.c.y_dc_scale_table, MPEG1_DC_SCALE_TABLE);
    }

    #[test]
    fn rv20_header_b_frame_max_qscale() {
        // pict_type=3 (B), qscale=31, picture_number=255, no_rounding=1.
        let mut m = rv20_ctx();
        m.s.c.pict_type = 3;
        m.s.c.qscale = 31;
        m.s.picture_number = 255;
        m.s.c.no_rounding = 1;
        assert_eq!(header(&mut m), 0);
        assert_eq!(m.s.pb.put_bits_count(), 23);
        assert_eq!(bytes(&mut m), vec![0xdf, 0xff, 0x02]);
        assert_eq!(m.s.c.h263_aic, 0);
    }

    #[test]
    fn rv20_header_negative_picture_number() {
        // put_sbits(8, -1) writes 0xff (low 8 bits of the signed value).
        let mut m = rv20_ctx();
        m.s.c.pict_type = 1;
        m.s.c.qscale = 1;
        m.s.picture_number = -1;
        m.s.c.no_rounding = 0;
        assert_eq!(header(&mut m), 0);
        assert_eq!(bytes(&mut m), vec![0x41, 0xff, 0x00]);
    }

    #[test]
    fn rv20_header_qscale_range() {
        // qscale is a raw 5-bit field: 1..=31 all round-trip.
        for q in 1..=31i32 {
            let mut m = rv20_ctx();
            m.s.c.pict_type = 1;
            m.s.c.qscale = q;
            m.s.picture_number = 0;
            m.s.c.no_rounding = 0;
            assert_eq!(header(&mut m), 0);
            let b = bytes(&mut m);
            // bits 3..7 of the header hold qscale (pict_type 2 + reserved 1
            // precede it), i.e. the low 5 bits of the first byte.
            let field = b[0] & 0x1f;
            assert_eq!(field, q as u8, "qscale {q}");
        }
    }

    #[test]
    fn rv20_header_mba_length_boundaries() {
        // ff_mba_max = [47, 98, 395, 1583, 6335, 9215]
        // ff_mba_length = [6, 7, 9, 11, 13, 14, 14]
        // header_bits = 17 + mba_length (17 = 2+1+5+8+1).
        let cases: &[(i32, i32)] = &[
            (1, 6),
            (48, 6),
            (49, 7),
            (99, 7),
            (100, 9),
            (396, 9),
            (397, 11),
            (1584, 11),
            (1585, 13),
            (6336, 13),
            (6337, 14),
            (9216, 14),
            (9217, 14),
        ];
        for &(mb_num, len) in cases {
            let mut m = rv20_ctx();
            m.s.c.mb_num = mb_num;
            m.s.c.mb_width = 1;
            m.s.c.mb_height = mb_num;
            m.s.c.pict_type = 1;
            m.s.c.qscale = 3;
            m.s.picture_number = 0;
            m.s.c.no_rounding = 0;
            assert_eq!(header(&mut m), 0, "mb_num {mb_num}");
            assert_eq!(
                m.s.pb.put_bits_count(),
                17 + len,
                "mb_num {mb_num}: mba length"
            );
        }
    }

    #[test]
    fn rv20_header_resets_mb_before_mba() {
        // The C code does `s->c.mb_x = s->c.mb_y = 0;` BEFORE
        // `ff_h263_encode_mba(s)`, so the picture header always writes
        // mb_pos = 0 (a zero field of ff_mba_length[i] bits), regardless of
        // the incoming mb_x/mb_y.  mb_num (which selects the field width)
        // is *not* reset.
        let mut m = rv20_ctx();
        m.s.c.pict_type = 1;
        m.s.c.qscale = 3;
        m.s.picture_number = 0;
        m.s.c.no_rounding = 0;
        m.s.c.mb_x = 3;
        m.s.c.mb_y = 2;
        assert_eq!(header(&mut m), 0);
        assert_eq!(m.s.pb.put_bits_count(), 23);
        assert_eq!(bytes(&mut m), vec![0x43, 0x00, 0x00]);
        // mb_x/mb_y were reset by the header.
        assert_eq!((m.s.c.mb_x, m.s.c.mb_y), (0, 0));
    }

    #[test]
    fn rv20_h263_encode_mba_direct() {
        // mb_num=12 -> 6 bits, mb_pos=0 -> 000000.
        let mut s = MPVEncContext::default();
        s.pb = Pb::with_size(16);
        s.c.mb_num = 12;
        s.c.mb_width = 4;
        s.c.mb_x = 0;
        s.c.mb_y = 0;
        ff_h263_encode_mba(&mut s);
        assert_eq!(s.pb.put_bits_count(), 6);
        s.pb.flush_put_bits();
        assert_eq!(s.pb.output(), &[0x00]);

        // mb_pos = 11 -> 001011.
        let mut s = MPVEncContext::default();
        s.pb = Pb::with_size(16);
        s.c.mb_num = 12;
        s.c.mb_width = 4;
        s.c.mb_x = 3;
        s.c.mb_y = 2;
        ff_h263_encode_mba(&mut s);
        s.pb.flush_put_bits();
        assert_eq!(s.pb.output(), &[0x2c]);

        // mb_num=49 -> 7 bits, mb_pos=0x55 -> 1010101.
        let mut s = MPVEncContext::default();
        s.pb = Pb::with_size(16);
        s.c.mb_num = 49;
        s.c.mb_width = 1;
        s.c.mb_x = 0;
        s.c.mb_y = 0x55;
        ff_h263_encode_mba(&mut s);
        assert_eq!(s.pb.put_bits_count(), 7);
        s.pb.flush_put_bits();
        assert_eq!(s.pb.output(), &[0xaa]);
    }

    #[test]
    fn rv20_descriptor_values() {
        assert_eq!(FF_RV20_ENCODER_NAME, "rv20");
        assert_eq!(FF_RV20_ENCODER_LONG_NAME, "RealVideo 2.0");
        assert_eq!(FF_RV20_ENCODER_MEDIA_TYPE, AVMEDIA_TYPE_VIDEO);
        assert_eq!(FF_RV20_ENCODER_CODEC_ID, AV_CODEC_ID_RV20);
        assert_eq!(
            FF_RV20_ENCODER_CAPABILITIES,
            AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE
        );
        assert_eq!(
            FF_RV20_ENCODER_PRIV_DATA_SIZE,
            core::mem::size_of::<MPVMainEncContext>()
        );
        assert_eq!(FF_RV20_ENCODER_CAPS_INTERNAL, 1 << 1);
        assert_eq!(FF_RV20_ENCODER_PIX_FMT, AV_PIX_FMT_YUV420P);
        assert_eq!(FF_RV20_ENCODER_COLOR_RANGES, AVCOL_RANGE_MPEG);
    }

    #[test]
    fn rv20_aic_dc_scale_table_shape() {
        // ff_aic_dc_scale_table = 0,2,4,...,62; ff_mpeg1_dc_scale_table = 8 x32.
        assert_eq!(AIC_DC_SCALE_TABLE.len(), 32);
        for (i, &v) in AIC_DC_SCALE_TABLE.iter().enumerate() {
            assert_eq!(v, 2 * i as u8);
        }
        assert!(MPEG1_DC_SCALE_TABLE.iter().all(|&v| v == 8));
    }
}
