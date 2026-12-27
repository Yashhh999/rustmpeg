//! RV10 encoder — literal port of FFmpeg release/9.1
//! `libavcodec/rv10enc.c`.
//!
//! # Provenance
//!
//! The primary source is `libavcodec/rv10enc.c` (release/9.1,
//! `6f15ff604593a812df10eb506960fe870557fc76`).  The file is a thin
//! codec-specific layer on top of the generic DCT encoder core:
//!
//! * `MPVMainEncContext` / `MPVEncContext` / `MpegEncContext` / `Pb` /
//!   `Avctx` — [`crate::mpegvideo_enc`] (the port of `mpegvideo_enc.c`,
//!   `mpegvideo.h`, `mpegvideoenc.h`, `put_bits.h`).
//! * `ff_mpv_encode_init` — `crate::mpegvideo_enc` (the port of
//!   `mpegvideo_enc.c`).
//! * `AV_PICTURE_TYPE_I` / `AV_PICTURE_TYPE_P` — `libavcodec/defs.h`.
//! * `AVERROR(EINVAL)` / `AVERROR(ENOSYS)` — `libavutil/error.h`.
//! * `AV_CODEC_CAP_DR1` / `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE` —
//!   `libavcodec/codec.h`.
//! * `CODEC_LONG_NAME` / `CODEC_PIXFMTS` / `FF_CODEC_ENCODE_CB` /
//!   `FF_CODEC_CAP_INIT_CLEANUP` — `libavcodec/codec_internal.h`.
//! * `AVCOL_RANGE_MPEG` — `libavutil/pixfmt.h`.
//!
//! # Coverage
//!
//! Every function defined in `rv10enc.c` is ported:
//! [`rv10_encode_picture_header`], [`rv10_encode_init`] (C `av_cold`),
//! plus the `ff_rv10_encoder` `FFCodec` descriptor as data
//! (`RV10_ENCODER_*`).
//!
//! # Mapping onto the local model
//!
//! * C's `avctx->priv_data` (`MPVMainEncContext *`) is passed explicitly:
//!   [`rv10_encode_init`] takes `(&mut Avctx, &mut MPVMainEncContext)`.
//!   The crate's [`Avctx`](crate::mpegvideo_enc::Avctx) mirrors the
//!   `AVCodecContext` fields `mpegvideo_enc.c` touches (see its module
//!   docs).
//! * `put_bits_assume_flushed(&s->pb)` is a debug assertion in C
//!   (`av_assert0(s->bit_left == BUF_BITS)`); the Rust
//!   `Pb::assume_flushed` is the same no-op in release builds.
//! * `put_bits(&s->pb, n, v)` → `s.pb.put_bits(n, v)`; C's implicit
//!   `int` → `unsigned int` conversion of `qscale` /
//!   `mb_width * mb_height` is the Rust `as u64` (valid inputs are in
//!   range; see *Traps*).
//! * `int full_frame = 0` is a compile-time constant in C (nothing in
//!   `rv10enc.c` ever sets it); the port keeps the local and the
//!   `if (full_frame == 0)` branch literally.
//!
//! # Documented limits
//!
//! * **The H.263 macroblock writer is not wired into the generic core.**
//!   Upstream `ff_mpv_encode_init` calls `ff_h263_encode_init`
//!   (ituh263enc.c) for every `FMT_H263` codec, which sets
//!   `s->encode_mb = h263_encode_mb` when the codec did not set one.
//!   `ituh263enc.rs` is now ported (`h263_encode_mb` /
//!   `ff_h263_encode_init`), but `crate::mpegvideo_enc` still carries its
//!   own generic-fields-only `ff_h263_encode_init` and `ff_mpv_encode_init`
//!   calls *that* one, so `MPVEncContext::encode_mb` stays `None` and the
//!   full `ff_mpv_encode_picture` path cannot run (it would panic at
//!   `s.encode_mb.unwrap()`).  This module therefore ports the
//!   header/init layer only; the oracle tests exercise
//!   [`rv10_encode_picture_header`] directly and compare its 35-bit
//!   output against real ffmpeg 9.1.
//! * **Codec registration is not wired.**  `ff_rv10_encoder` (the
//!   `FFCodec` descriptor) and the `AVOption`/`AVClass` machinery cannot
//!   be registered without editing `lib.rs` (forbidden).  The descriptor
//!   is ported as data.
//! * **`av_log` / `avpriv_report_missing_feature` have no sink.**  The two
//!   error paths log (AV_LOG_ERROR "width and height must be a multiple
//!   of 16", AV_LOG_WARNING "Missing feature ...") and return; the
//!   messages are recorded in comments.
//! * **`priv_data_size`.**  C uses `sizeof(MPVMainEncContext)`; the Rust
//!   layout differs, so no ABI constant is exposed.
//!
//! # Traps
//!
//! * The picture header is exactly **35 bits**: marker(1) +
//!   `pict_type == P`(1) + not-PB-mframe(1) + qscale(5) + mb_x(6) +
//!   mb_y(6) + `mb_width * mb_height`(12) + ignored(3).  The `I` branch
//!   is empty (no MPEG-style DC coding), so I and P headers are the same
//!   length.
//! * `qscale` is written with `put_bits(5, ...)`; C's `av_assert2`
//!   requires `0 <= qscale < 32`.  The generic core clips qscale to
//!   `[qmin, qmax]` (default `[2, 31]`), so the precondition holds.
//! * The 12-bit macroblock count is `mb_width * mb_height`, not
//!   `width * height`; the init check `width * height >= 1U << 20`
//!   guarantees it fits (mb_count < 4096).
//! * The size check compares the **int product** against `1U << 20`
//!   (unsigned): C converts the (possibly wrapped) int to `unsigned`.
//!   The port uses `wrapping_mul` + `as u32` to match.
//! * `(width | height) & 15` is a bitwise OR of the raw dimensions, not
//!   `width & 15 | height & 15` (equivalent, but the literal form is
//!   kept).
//! * `rv10_encode_init` sets `encode_picture_header` **before** the
//!   dimension checks; on failure the context is left with the callback
//!   installed (C does the same — `FF_CODEC_CAP_INIT_CLEANUP` then calls
//!   `ff_mpv_encode_end`).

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
    clippy::missing_errors_doc
)]

use crate::mpegvideo_enc::{
    ff_mpv_encode_init, Avctx, MPVMainEncContext, AVERROR_EINVAL,
};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RV10};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

// ---------------------------------------------------------------------------
// Constants (defs.h / error.h / codec.h / codec_internal.h / pixfmt.h)
// ---------------------------------------------------------------------------

/// `AVERROR(ENOSYS)` = -38 (errno ENOSYS).
const AVERROR_ENOSYS: i32 = -38;

/// `AV_PICTURE_TYPE_I` (libavcodec/defs.h).
const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P` (libavcodec/defs.h).
const AV_PICTURE_TYPE_P: i32 = 2;

/// `AV_CODEC_CAP_DR1` (libavcodec/codec.h).
const AV_CODEC_CAP_DR1: i32 = 1 << 1;
/// `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE` (libavcodec/codec.h).
const AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE: i32 = 1 << 20;

/// `AVCOL_RANGE_MPEG` (libavutil/pixfmt.h).
const AVCOL_RANGE_MPEG: i32 = 1;

/// `FF_CODEC_CAP_INIT_CLEANUP` (libavcodec/codec_internal.h).
const FF_CODEC_CAP_INIT_CLEANUP: u32 = 1 << 1;

// ---------------------------------------------------------------------------
// rv10_encode_picture_header (rv10enc.c)
// ---------------------------------------------------------------------------

/// `rv10_encode_picture_header` (rv10enc.c).
///
/// Writes the 35-bit RV10 picture header (see module docs).  C signature:
/// `static int rv10_encode_picture_header(MPVMainEncContext *const m)`.
pub fn rv10_encode_picture_header(m: &mut MPVMainEncContext) -> i32 {
    let s = &mut m.s;
    let full_frame = 0; // C: int full_frame = 0; (never assigned)

    s.pb.assume_flushed(); // put_bits_assume_flushed(&s->pb)

    s.pb.put_bits(1, 1); // marker

    s.pb.put_bits(
        1,
        i32::from(s.c.pict_type == AV_PICTURE_TYPE_P) as u64,
    );

    s.pb.put_bits(1, 0); // not PB-mframe

    s.pb.put_bits(5, s.c.qscale as u64);

    if s.c.pict_type == AV_PICTURE_TYPE_I {
        // specific MPEG like DC coding not used
    }
    // if multiple packets per frame are sent, the position at which
    // to display the macroblocks is coded here
    if full_frame == 0 {
        s.pb.put_bits(6, 0); // mb_x
        s.pb.put_bits(6, 0); // mb_y
        s.pb.put_bits(12, (s.c.mb_width * s.c.mb_height) as u64);
    }

    s.pb.put_bits(3, 0); // ignored
    0
}

// ---------------------------------------------------------------------------
// rv10_encode_init (rv10enc.c)
// ---------------------------------------------------------------------------

/// `rv10_encode_init` (rv10enc.c, C `av_cold`).
///
/// C signature: `static av_cold int rv10_encode_init(AVCodecContext *avctx)`
/// with `MPVMainEncContext *m = avctx->priv_data`; the port takes the
/// context explicitly (see module docs).
pub fn rv10_encode_init(avctx: &mut Avctx, m: &mut MPVMainEncContext) -> i32 {
    m.encode_picture_header = Some(rv10_encode_picture_header);

    if (avctx.width | avctx.height) & 15 != 0 {
        // av_log(avctx, AV_LOG_ERROR,
        //        "width and height must be a multiple of 16\n");
        return AVERROR_EINVAL;
    }
    if avctx.width.wrapping_mul(avctx.height) as u32 >= 1 << 20 {
        // avpriv_report_missing_feature(avctx,
        //     "Encoding frames with %d (>= 4096) macroblocks",
        //     avctx.width * avctx.height >> 8);
        return AVERROR_ENOSYS;
    }

    ff_mpv_encode_init(avctx, m)
}

// ---------------------------------------------------------------------------
// ff_rv10_encoder (rv10enc.c) — the FFCodec descriptor, ported as data.
//
// The C struct is:
//   const FFCodec ff_rv10_encoder = {
//       .p.name         = "rv10",
//       CODEC_LONG_NAME("RealVideo 1.0"),
//       .p.type         = AVMEDIA_TYPE_VIDEO,
//       .p.id           = AV_CODEC_ID_RV10,
//       .p.priv_class   = &ff_mpv_enc_class,
//       .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
//       .priv_data_size = sizeof(MPVMainEncContext),
//       .init           = rv10_encode_init,
//       FF_CODEC_ENCODE_CB(ff_mpv_encode_picture),
//       .close          = ff_mpv_encode_end,
//       .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
//       CODEC_PIXFMTS(AV_PIX_FMT_YUV420P),
//       .color_ranges   = AVCOL_RANGE_MPEG,
//   };
// ---------------------------------------------------------------------------

/// `ff_rv10_encoder.p.name`.
pub const RV10_ENCODER_NAME: &str = "rv10";
/// `ff_rv10_encoder.p.long_name` (`CODEC_LONG_NAME`).
pub const RV10_ENCODER_LONG_NAME: &str = "RealVideo 1.0";
/// `ff_rv10_encoder.p.type`.
pub const RV10_ENCODER_TYPE: i32 = AVMEDIA_TYPE_VIDEO;
/// `ff_rv10_encoder.p.id`.
pub const RV10_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_RV10;
/// `ff_rv10_encoder.p.priv_class` — the shared `ff_mpv_enc_class` AVClass
/// (mpegvideoenc.c); the crate has no AVClass registration (see module
/// docs), so this is the upstream name.
pub const RV10_ENCODER_PRIV_CLASS: &str = "ff_mpv_enc_class";
/// `ff_rv10_encoder.p.capabilities`.
pub const RV10_ENCODER_CAPS: i32 = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;
/// `ff_rv10_encoder.p.pix_fmts` (`CODEC_PIXFMTS(AV_PIX_FMT_YUV420P)`).
pub const RV10_ENCODER_PIX_FMT_YUV420P: i32 = AV_PIX_FMT_YUV420P;
/// `ff_rv10_encoder.color_ranges`.
pub const RV10_ENCODER_COLOR_RANGE: i32 = AVCOL_RANGE_MPEG;
/// `ff_rv10_encoder.caps_internal`.
pub const RV10_ENCODER_CAPS_INTERNAL: u32 = FF_CODEC_CAP_INIT_CLEANUP;
/// `ff_rv10_encoder.init` (Rust signature: the C `avctx->priv_data` is
/// passed explicitly).
pub const RV10_ENCODER_INIT: fn(&mut Avctx, &mut MPVMainEncContext) -> i32 =
    rv10_encode_init;
/// `ff_rv10_encoder.cb.encode` (`FF_CODEC_ENCODE_CB(ff_mpv_encode_picture)`).
pub const RV10_ENCODER_ENCODE: fn(
    &mut Avctx,
    &mut MPVMainEncContext,
    &mut rustmpeg_util::AVPacket,
    Option<&rustmpeg_util::AVFrame>,
) -> i32 = crate::mpegvideo_enc::ff_mpv_encode_picture;
/// `ff_rv10_encoder.close`.
pub const RV10_ENCODER_CLOSE: fn(&mut Avctx, &mut MPVMainEncContext) -> i32 =
    crate::mpegvideo_enc::ff_mpv_encode_end;

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpegvideo_enc::Pb;

    /// A minimal `Avctx` for RV10: yuv420p, 1/25, 25 fps, gop 12.
    fn avctx(width: i32, height: i32) -> Avctx {
        let mut avctx = Avctx::default();
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx.codec_id = AV_CODEC_ID_RV10;
        avctx.codec_name = RV10_ENCODER_NAME;
        avctx.capabilities = RV10_ENCODER_CAPS;
        avctx.width = width;
        avctx.height = height;
        avctx.pix_fmt = AV_PIX_FMT_YUV420P;
        avctx.bit_rate = 200_000;
        avctx.gop_size = 12;
        avctx.max_b_frames = 0;
        avctx.time_base = rustmpeg_util::AVRational::new(1, 25);
        avctx.framerate = rustmpeg_util::AVRational::new(25, 1);
        avctx
    }

    /// Drive `rv10_encode_picture_header` on a bare context and return the
    /// written bits (MSB-first string) plus the flushed bytes.
    fn header_bits(pict_type: i32, qscale: i32, mb_width: i32, mb_height: i32) -> (String, Vec<u8>) {
        let mut m = MPVMainEncContext::default();
        m.s.c.pict_type = pict_type;
        m.s.c.qscale = qscale;
        m.s.c.mb_width = mb_width;
        m.s.c.mb_height = mb_height;
        m.s.pb = Pb::with_size(1024);
        assert_eq!(rv10_encode_picture_header(&mut m), 0);
        let nbits = m.s.pb.put_bits_count() as usize;
        m.s.pb.flush_put_bits();
        let bytes = m.s.pb.output().to_vec();
        let bits = bytes
            .iter()
            .map(|b| format!("{b:08b}"))
            .collect::<String>();
        (bits[..nbits].to_string(), bytes)
    }

    /// Independent MSB-first bit writer mirroring the C `put_bits` calls
    /// (used as a second golden for the hand-derived layout).
    fn golden_header(pict_type: i32, qscale: i32, mb_width: i32, mb_height: i32) -> String {
        let mut bits = String::new();
        let mut put = |n: u32, v: u32| {
            for i in (0..n).rev() {
                bits.push(if (v >> i) & 1 != 0 { '1' } else { '0' });
            }
        };
        put(1, 1); // marker
        put(1, u32::from(pict_type == AV_PICTURE_TYPE_P));
        put(1, 0); // not PB-mframe
        put(5, qscale as u32);
        let _ = pict_type == AV_PICTURE_TYPE_I; // empty I branch
        put(6, 0); // mb_x
        put(6, 0); // mb_y
        put(12, (mb_width * mb_height) as u32);
        put(3, 0); // ignored
        bits
    }

    #[test]
    fn picture_header_i_q2_64x48() {
        let (bits, bytes) = header_bits(AV_PICTURE_TYPE_I, 2, 4, 3);
        assert_eq!(bits, golden_header(AV_PICTURE_TYPE_I, 2, 4, 3));
        // 10000010 00000000 00000000 00001100 000 + 5 zero pad bits
        assert_eq!(bytes, vec![0x82, 0x00, 0x00, 0x0C, 0x00]);
        assert_eq!(bits.len(), 35);
    }

    #[test]
    fn picture_header_p_q5_176x144() {
        let (bits, bytes) = header_bits(AV_PICTURE_TYPE_P, 5, 11, 9);
        assert_eq!(bits, golden_header(AV_PICTURE_TYPE_P, 5, 11, 9));
        // 11000101 00000000 00000000 01100011 000 + 5 zero pad bits
        assert_eq!(bytes, vec![0xC5, 0x00, 0x00, 0x63, 0x00]);
        assert_eq!(bits.len(), 35);
    }

    #[test]
    fn picture_header_i_q31_32x32() {
        let (bits, bytes) = header_bits(AV_PICTURE_TYPE_I, 31, 2, 2);
        assert_eq!(bits, golden_header(AV_PICTURE_TYPE_I, 31, 2, 2));
        // 10011111 00000000 00000000 00000100 000 + 5 zero pad bits
        assert_eq!(bytes, vec![0x9F, 0x00, 0x00, 0x04, 0x00]);
    }

    #[test]
    fn picture_header_p_q2_16x16() {
        let (bits, bytes) = header_bits(AV_PICTURE_TYPE_P, 2, 1, 1);
        assert_eq!(bits, golden_header(AV_PICTURE_TYPE_P, 2, 1, 1));
        // 11000010 00000000 00000000 00000001 000 + 5 zero pad bits
        assert_eq!(bytes, vec![0xC2, 0x00, 0x00, 0x01, 0x00]);
    }

    #[test]
    fn picture_header_qscale_bounds() {
        // qscale 0 and 31 are the valid extremes of the 5-bit field.
        for q in [0, 1, 2, 31] {
            let (bits, _) = header_bits(AV_PICTURE_TYPE_I, q, 1, 1);
            assert_eq!(bits, golden_header(AV_PICTURE_TYPE_I, q, 1, 1), "q={q}");
        }
    }

    #[test]
    fn encode_init_rejects_odd_dimensions() {
        for (w, h) in [(17, 16), (16, 17), (17, 17), (1, 1), (31, 16)] {
            let mut avctx = avctx(w, h);
            let mut m = MPVMainEncContext::default();
            assert_eq!(
                rv10_encode_init(&mut avctx, &mut m),
                AVERROR_EINVAL,
                "{w}x{h}"
            );
            // The callback is installed before the checks (C order).
            assert!(m.encode_picture_header.is_some());
        }
    }

    #[test]
    fn encode_init_rejects_too_large() {
        // width * height >= 1U << 20 (macroblocks >= 4096).
        for (w, h) in [(1024, 1024), (2048, 512), (4096, 256), (1040, 1024)] {
            let mut avctx = avctx(w, h);
            let mut m = MPVMainEncContext::default();
            assert_eq!(
                rv10_encode_init(&mut avctx, &mut m),
                AVERROR_ENOSYS,
                "{w}x{h}"
            );
        }
    }

    #[test]
    fn encode_init_valid_context() {
        let mut avctx = avctx(64, 48);
        let mut m = MPVMainEncContext::default();
        assert_eq!(rv10_encode_init(&mut avctx, &mut m), 0);
        assert_eq!(
            m.encode_picture_header,
            Some(rv10_encode_picture_header as fn(&mut MPVMainEncContext) -> i32)
        );
        let s = &m.s;
        assert_eq!(s.c.codec_id, AV_CODEC_ID_RV10);
        assert_eq!(s.c.width, 64);
        assert_eq!(s.c.height, 48);
        assert_eq!(s.c.mb_width, 4);
        assert_eq!(s.c.mb_height, 3);
        assert_eq!(s.c.out_format, 2); // FMT_H263
        assert_eq!(s.c.low_delay, 1);
        assert_eq!(s.c.encoding, 1);
        assert_eq!(avctx.delay, 0);
        assert_eq!(avctx.has_b_frames, 0);
        assert!(s.pb.put_bits_count() >= 0);
        // The generic core leaves encode_mb unset (ituh263enc.c not ported).
        assert!(s.encode_mb.is_none());
    }

    #[test]
    fn descriptor_constants() {
        assert_eq!(RV10_ENCODER_NAME, "rv10");
        assert_eq!(RV10_ENCODER_LONG_NAME, "RealVideo 1.0");
        assert_eq!(RV10_ENCODER_TYPE, 0); // AVMEDIA_TYPE_VIDEO
        assert_eq!(RV10_ENCODER_CODEC_ID, 5); // AV_CODEC_ID_RV10
        assert_eq!(RV10_ENCODER_CAPS, (1 << 1) | (1 << 20));
        assert_eq!(RV10_ENCODER_PIX_FMT_YUV420P, 0);
        assert_eq!(RV10_ENCODER_COLOR_RANGE, 1); // AVCOL_RANGE_MPEG
        assert_eq!(RV10_ENCODER_CAPS_INTERNAL, 1 << 1);

        // The descriptor's `.init` function pointer is the real
        // `rv10_encode_init` — call it through the constant.
        let mut avctx = avctx(64, 48);
        let mut m = MPVMainEncContext::default();
        assert_eq!(RV10_ENCODER_INIT(&mut avctx, &mut m), 0);
        assert!(m.encode_picture_header.is_some());
    }
}
