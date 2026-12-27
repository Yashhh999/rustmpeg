//! `libavcodec/parsers.c` — the FFmpeg codec-parser registry (release/9.1).
//!
//! # What the C file is
//!
//! `parsers.c` is *only* a registry. It contains:
//!
//! 1. one `extern const FFCodecParser ff_*_parser;` declaration per parser
//!    (69 of them, audio + video + image + subtitle), in a fixed order;
//! 2. `#include "libavcodec/parser_list.c"` — a *configure-generated* file
//!    (`print_enabled_components libavcodec/parser_list.c FFCodecParser
//!    parser_list $PARSER_LIST`, where `PARSER_LIST` is
//!    `find_things_extern parser FFCodecParser libavcodec/parsers.c`, i.e.
//!    the extern declarations above scanned in order) that expands to
//!
//!    ```c
//!    static const FFCodecParser * const parser_list[] = {
//!        &ff_aac_parser, &ff_aac_latm_parser, ..., &ff_xwd_parser, NULL
//!    };
//!    ```
//!
//!    (the enabled parsers, in declaration order, NULL-terminated);
//! 3. the single function `av_parser_iterate(void **opaque)`, which walks
//!    that array:
//!
//!    ```c
//!    const AVCodecParser *av_parser_iterate(void **opaque)
//!    {
//!        uintptr_t i = (uintptr_t)*opaque;
//!        const FFCodecParser *p = parser_list[i];
//!        if (p) {
//!            *opaque = (void*)(i + 1);
//!            return &p->p;
//!        }
//!        return NULL;
//!    }
//!    ```
//!
//! The actual parse callbacks live in the per-codec `*_parser.c` files; the
//! framework (`av_parser_init` / `av_parser_parse2` / `av_parser_close`,
//! `ff_combine_frame`, `AVCodecParserContext`) is `libavcodec/parser.c`,
//! ported in [`rustmpeg_codec_core::parser`].
//!
//! # Crate topology
//!
//! The 69 C parsers are sharded across the `rustmpeg-codecs-*` crates (and one
//! format crate). This module is the **video** slice of the registry; the
//! full declaration order is preserved in [`C_PARSER_DECL_ORDER`] and the
//! per-crate homes are:
//!
//! | C extern | Rust home | status |
//! |---|---|---|
//! | `ff_aac_parser` | `rustmpeg-codecs-audio::aac_parser` | ported |
//! | `ff_aac_latm_parser` | `rustmpeg-codecs-audio::latm_parser` | ported |
//! | `ff_ac3_parser` | `rustmpeg-codecs-audio::ac3_parser` | ported |
//! | `ff_adx_parser` | `rustmpeg-codecs-audio::adx_parser` | ported |
//! | `ff_ahx_parser` | `rustmpeg-codecs-audio::ahx_parser` | ported |
//! | `ff_amr_parser` | `rustmpeg-codecs-audio::amr_parser` | ported |
//! | `ff_apv_parser` | `crate::apv_parser` | **ported (here)** |
//! | `ff_av1_parser` | `crate::av1_parser` | **ported (here)** |
//! | `ff_avs2_parser` | `crate::avs2_parser` | **ported (here)** |
//! | `ff_avs3_parser` | `crate::avs3_parser` | **ported (here)** |
//! | `ff_bmp_parser` | `rustmpeg-codecs-image::bmp_parser` | ported |
//! | `ff_cavsvideo_parser` | `crate::cavs::CavsParser` | **ported (here, `Parser` trait)** |
//! | `ff_cook_parser` | `rustmpeg-codecs-audio::cook_parser` | ported |
//! | `ff_cri_parser` | `rustmpeg-codecs-image::cri_parser` | ported |
//! | `ff_dca_parser` | `rustmpeg-codecs-audio::dca_parser` | ported |
//! | `ff_dirac_parser` | `rustmpeg-codecs-image::dirac_parser` | ported |
//! | `ff_dnxhd_parser` | `crate::dnxhd_parser` | scaffold (empty) |
//! | `ff_dnxuc_parser` | `crate::dnxuc_parser` | scaffold (empty) |
//! | `ff_dolby_e_parser` | `rustmpeg-codecs-audio::dolby_e_parser` | ported |
//! | `ff_dpx_parser` | `rustmpeg-codecs-image::dpx_parser` | ported |
//! | `ff_dvaudio_parser` | `rustmpeg-codecs-audio::dvaudio_parser` | ported |
//! | `ff_dvbsub_parser` | `rustmpeg-codecs-image::dvbsub_parser` | ported |
//! | `ff_dvdsub_parser` | `rustmpeg-codecs-image::dvdsub_parser` | ported |
//! | `ff_dvd_nav_parser` | `rustmpeg-codecs-image::dvd_nav_parser` | ported |
//! | `ff_evc_parser` | `crate::evc_parser` | scaffold (empty) |
//! | `ff_flac_parser` | `rustmpeg-formats-flac::flac_parser` | ported |
//! | `ff_ftr_parser` | `rustmpeg-codecs-audio::ftr_parser` | ported |
//! | `ff_ffv1_parser` | — (`ffv1_parse.c` helpers in `crate::ffv1dec`) | not exposed |
//! | `ff_g723_1_parser` | `rustmpeg-codecs-audio::g723_1_parser` | ported |
//! | `ff_g729_parser` | `rustmpeg-codecs-audio::g729_parser` | ported |
//! | `ff_gif_parser` | `rustmpeg-codecs-image::gif_parser` | ported |
//! | `ff_gsm_parser` | `rustmpeg-codecs-audio::gsm_parser` | ported |
//! | `ff_h261_parser` | — | pending |
//! | `ff_h263_parser` | — | pending |
//! | `ff_h264_parser` | `crate::h264_parser` | scaffold (empty) |
//! | `ff_hevc_parser` | — (`libavcodec/hevc/parser.c`) | pending |
//! | `ff_hdr_parser` | `rustmpeg-codecs-image::hdr_parser` | ported |
//! | `ff_ipu_parser` | — | pending |
//! | `ff_jpeg2000_parser` | `rustmpeg-codecs-image::jpeg2000_parser` | ported |
//! | `ff_jpegxl_parser` | `rustmpeg-codecs-image::jpegxl_parser` | ported |
//! | `ff_jpegxs_parser` | `rustmpeg-codecs-image::jpegxs_parser` | ported |
//! | `ff_lcevc_parser` | `crate::lcevc_parser` | scaffold (empty) |
//! | `ff_misc4_parser` | `rustmpeg-codecs-audio::misc4_parser` | ported |
//! | `ff_mjpeg_parser` | `rustmpeg-codecs-image::mjpeg_parser` | ported |
//! | `ff_mlp_parser` | `rustmpeg-codecs-audio::mlp_parser` | ported |
//! | `ff_mpeg4video_parser` | `crate::mpeg4video_parser` | **ported (here)** |
//! | `ff_mpegaudio_parser` | `rustmpeg-codecs-audio::mpegaudio_parser` | ported |
//! | `ff_mpegvideo_parser` | `crate::mpegvideo_parser` | **ported (here)** |
//! | `ff_opus_parser` | `rustmpeg-codecs-audio::opus_parser` | ported |
//! | `ff_prores_parser` | `rustmpeg-codecs-image::prores_parser` | ported |
//! | `ff_png_parser` | `rustmpeg-codecs-image::png_parser` | ported |
//! | `ff_pnm_parser` | `rustmpeg-codecs-image::pnm_parser` | ported |
//! | `ff_prores_raw_parser` | `rustmpeg-codecs-image::prores_raw_parser` | ported |
//! | `ff_qoi_parser` | `rustmpeg-codecs-image::qoi_parser` | ported |
//! | `ff_rv34_parser` | `crate::rv34_parser` | scaffold (empty) |
//! | `ff_rw2_parser` | `rustmpeg-codecs-image::rw2_parser` | ported |
//! | `ff_sbc_parser` | `rustmpeg-codecs-audio::sbc_parser` | ported |
//! | `ff_sipr_parser` | `rustmpeg-codecs-audio::sipr_parser` | ported |
//! | `ff_tak_parser` | `rustmpeg-codecs-audio::tak_parser` | ported |
//! | `ff_vc1_parser` | — | pending |
//! | `ff_vorbis_parser` | `rustmpeg-codecs-audio::vorbis_parser` | ported |
//! | `ff_vp3_parser` | `crate::vp3_parser` | **ported (here)** |
//! | `ff_vp8_parser` | `rustmpeg-codecs-image::vp8_parser` | ported |
//! | `ff_vp9_parser` | `rustmpeg-codecs-image::vp9_parser` | ported |
//! | `ff_vvc_parser` | `crate::vvc_parser` | scaffold (empty) |
//! | `ff_webp_parser` | `rustmpeg-codecs-image::webp_parser` | ported |
//! | `ff_xbm_parser` | `rustmpeg-codecs-image::xbm_parser` | ported |
//! | `ff_xma_parser` | `rustmpeg-codecs-audio::xma_parser` | ported |
//! | `ff_xwd_parser` | `rustmpeg-codecs-image::xwd_parser` | ported |
//!
//! [`parser_list()`] is the video slice of the generated array: the eight
//! parsers this crate exposes as [`AVCodecParser`] descriptors, in C
//! declaration order. The empty scaffolds (`dnxhd`, `dnxuc`, `evc`, `h264`,
//! `lcevc`, `rv34`, `vvc`, `qpfile`) and the pending parsers are *not*
//! referenced — their modules are 0-byte stubs or absent, so a Rust
//! reference would not compile. They join the list as they are ported.
//!
//! # Representation notes
//!
//! * C's `extern const FFCodecParser ff_x_parser;` is a static object; the
//!   local descriptors are built on demand (`AVCodecParser::new` is not a
//!   `const fn` because the factory is a closure), so each extern becomes a
//!   zero-argument constructor fn [`ff_x_parser()`] returning a fresh copy.
//!   `AVCodecParser` is `Copy`, so the value semantics match the C pointer
//!   semantics for every observable use.
//! * The generated `parser_list[]` is an array of pointers into the static
//!   descriptors; [`parser_list()`] returns the owned descriptors in the same
//!   order (a `Vec` because they are constructed, not `static`).
//! * [`av_parser_iterate()`] is the literal port: `opaque` is the C
//!   `void **opaque` iteration state (a `usize` cursor, start at 0), the
//!   return is the C `const AVCodecParser *` (`Option` instead of NULL), and
//!   the cursor advances by one only when a parser is returned. The C array
//!   is NULL-terminated; the Rust `Option` is the terminator.
//! * [`video_parser_registry()`] materialises the list as a
//!   [`ParserRegistry`] so the shared framework
//!   ([`rustmpeg_codec_core::parser::av_parser_init`] /
//!   [`rustmpeg_codec_core::parser::av_parser_parse2`] /
//!   [`rustmpeg_codec_core::parser::av_parser_close`]) can drive it exactly
//!   like C's global `parser_list[]`.
//! * `ff_cavsvideo_parser`: the CAVS parser is ported in [`crate::cavs`] as a
//!   simple [`rustmpeg_codec_core::traits::Parser`] adapter (its metadata
//!   side — width/height/pict_type — is not carried, see that module). It is
//!   wrapped here in [`rustmpeg_codec_core::parser::SimpleParser`] to produce
//!   the descriptor; packet splitting is identical to C, side info is not
//!   propagated (the documented `SimpleParser` limit).
//! # Traps
//!
//! * C's `av_parser_iterate` casts the `void *` cursor to `uintptr_t` and
//!   back; indexing past the NULL terminator is UB. The Rust port returns
//!   `None` for any cursor past the end (and does not advance it), so a
//!   misbehaving caller cannot read out of bounds.
//! * The C `parser_list[]` order is the *extern declaration order in
//!   parsers.c*, not alphabetical and not the Makefile order. [`C_PARSER_DECL_ORDER`]
//!   pins it; the test suite checks the video slice against it.
//! * `av_parser_init` (parser.c) matches the *first* registered parser whose
//!   `codec_ids` contains the codec id, so list order is observable when two
//!   parsers share a codec id (none do in the video slice).
//!
//! # Documented limits
//!
//! * Only the video parsers implemented in this crate are in
//!   [`parser_list()`]; the audio/image parsers are registered by their own
//!   crates (a future top-level registry will concatenate the slices in
//!   [`C_PARSER_DECL_ORDER`] order, like C's single global array).
//! * The C `FFCodecParser` prefix carries `priv_data_size` / `init` /
//!   `parse` / `close`; the local [`AVCodecParser`] folds the factory into
//!   the descriptor (see `rustmpeg-codec-core`'s `parser` module docs).
//! * `av_log` output is not modelled (no logging backend).

// Casts mirror the C implicit conversions of the original code; the module
// itself does no arithmetic, but the descriptors it forwards to do.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::too_many_lines,
    clippy::similar_names
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CAVS;
use rustmpeg_codec_core::parser::{
    av_parser_init, AVCodecParser, AVCodecParserContext, ParserRegistry, SimpleParser,
};

use crate::apv_parser;
use crate::av1_parser;
use crate::avs2_parser::Avs2Parser;
use crate::avs3_parser::Avs3Parser;
use crate::cavs::CavsParser;
use crate::mpeg4video_parser;
use crate::mpegvideo_parser::MpegVideoParser;
use crate::vp3_parser;

/// The `extern const FFCodecParser ff_*_parser;` declaration order in
/// `libavcodec/parsers.c` (release/9.1), which is also the order of the
/// configure-generated `parser_list[]` array. All 69 entries; the video
/// slice is the subset this crate provides (see the module docs).
pub const C_PARSER_DECL_ORDER: &[&str] = &[
    "ff_aac_parser",
    "ff_aac_latm_parser",
    "ff_ac3_parser",
    "ff_adx_parser",
    "ff_ahx_parser",
    "ff_amr_parser",
    "ff_apv_parser",
    "ff_av1_parser",
    "ff_avs2_parser",
    "ff_avs3_parser",
    "ff_bmp_parser",
    "ff_cavsvideo_parser",
    "ff_cook_parser",
    "ff_cri_parser",
    "ff_dca_parser",
    "ff_dirac_parser",
    "ff_dnxhd_parser",
    "ff_dnxuc_parser",
    "ff_dolby_e_parser",
    "ff_dpx_parser",
    "ff_dvaudio_parser",
    "ff_dvbsub_parser",
    "ff_dvdsub_parser",
    "ff_dvd_nav_parser",
    "ff_evc_parser",
    "ff_flac_parser",
    "ff_ftr_parser",
    "ff_ffv1_parser",
    "ff_g723_1_parser",
    "ff_g729_parser",
    "ff_gif_parser",
    "ff_gsm_parser",
    "ff_h261_parser",
    "ff_h263_parser",
    "ff_h264_parser",
    "ff_hevc_parser",
    "ff_hdr_parser",
    "ff_ipu_parser",
    "ff_jpeg2000_parser",
    "ff_jpegxl_parser",
    "ff_jpegxs_parser",
    "ff_lcevc_parser",
    "ff_misc4_parser",
    "ff_mjpeg_parser",
    "ff_mlp_parser",
    "ff_mpeg4video_parser",
    "ff_mpegaudio_parser",
    "ff_mpegvideo_parser",
    "ff_opus_parser",
    "ff_prores_parser",
    "ff_png_parser",
    "ff_pnm_parser",
    "ff_prores_raw_parser",
    "ff_qoi_parser",
    "ff_rv34_parser",
    "ff_rw2_parser",
    "ff_sbc_parser",
    "ff_sipr_parser",
    "ff_tak_parser",
    "ff_vc1_parser",
    "ff_vorbis_parser",
    "ff_vp3_parser",
    "ff_vp8_parser",
    "ff_vp9_parser",
    "ff_vvc_parser",
    "ff_webp_parser",
    "ff_xbm_parser",
    "ff_xma_parser",
    "ff_xwd_parser",
];

/// `extern const FFCodecParser ff_apv_parser;` (`libavcodec/apv_parser.c`).
#[must_use]
pub fn ff_apv_parser() -> AVCodecParser {
    apv_parser::apv_parser_descriptor()
}

/// `extern const FFCodecParser ff_av1_parser;` (`libavcodec/av1_parser.c`).
#[must_use]
pub fn ff_av1_parser() -> AVCodecParser {
    av1_parser::av1_parser_descriptor()
}

/// `extern const FFCodecParser ff_avs2_parser;` (`libavcodec/avs2_parser.c`).
#[must_use]
pub fn ff_avs2_parser() -> AVCodecParser {
    Avs2Parser::descriptor()
}

/// `extern const FFCodecParser ff_avs3_parser;` (`libavcodec/avs3_parser.c`).
#[must_use]
pub fn ff_avs3_parser() -> AVCodecParser {
    Avs3Parser::descriptor()
}

/// `extern const FFCodecParser ff_cavsvideo_parser;` (`libavcodec/cavs_parser.c`).
///
/// The CAVS parser is a
/// [`rustmpeg_codec_core::traits::Parser`]-trait adapter ([`CavsParser`]); it
/// is wrapped in [`SimpleParser`] to produce the descriptor. Packet splitting
/// is C-identical; the metadata side (width/height/pict_type) is not
/// propagated (the documented `SimpleParser` limit).
#[must_use]
pub fn ff_cavsvideo_parser() -> AVCodecParser {
    AVCodecParser::new(
        &[AV_CODEC_ID_CAVS],
        "cavsvideo",
        || Box::new(SimpleParser::new(CavsParser::new())),
    )
}

/// `extern const FFCodecParser ff_mpeg4video_parser;`
/// (`libavcodec/mpeg4video_parser.c`).
#[must_use]
pub fn ff_mpeg4video_parser() -> AVCodecParser {
    mpeg4video_parser::ff_mpeg4video_parser()
}

/// `extern const FFCodecParser ff_mpegvideo_parser;`
/// (`libavcodec/mpegvideo_parser.c`).
#[must_use]
pub fn ff_mpegvideo_parser() -> AVCodecParser {
    MpegVideoParser::descriptor()
}

/// `extern const FFCodecParser ff_vp3_parser;` (`libavcodec/vp3_parser.c`).
#[must_use]
pub fn ff_vp3_parser() -> AVCodecParser {
    vp3_parser::FF_VP3_PARSER
}

/// The configure-generated `libavcodec/parser_list.c` array, video slice:
/// the parsers this crate exposes, in C declaration order.
///
/// C's array is `static const FFCodecParser * const parser_list[]` (NULL
/// terminated); the Rust port returns owned descriptors (the local
/// descriptors are constructed, not `static`). The full C array also
/// contains the audio/image parsers owned by the other crates (see
/// [`C_PARSER_DECL_ORDER`] and the module docs).
#[must_use]
pub fn parser_list() -> Vec<AVCodecParser> {
    vec![
        ff_apv_parser(),
        ff_av1_parser(),
        ff_avs2_parser(),
        ff_avs3_parser(),
        ff_cavsvideo_parser(),
        ff_mpeg4video_parser(),
        ff_mpegvideo_parser(),
        ff_vp3_parser(),
    ]
}

/// `av_parser_iterate()` (`libavcodec/parsers.c`): iterate over the video
/// parser list.
///
/// `opaque` is the C `void **opaque` iteration state (a cursor, start at 0).
/// Returns the next [`AVCodecParser`] and advances the cursor, or `None` at
/// the end of the list (the C NULL terminator). The literal C body:
///
/// ```c
/// uintptr_t i = (uintptr_t)*opaque;
/// const FFCodecParser *p = parser_list[i];
/// if (p) { *opaque = (void*)(i + 1); return &p->p; }
/// return NULL;
/// ```
#[must_use]
pub fn av_parser_iterate(opaque: &mut usize) -> Option<AVCodecParser> {
    let list = parser_list();
    let parser = list.get(*opaque).copied();
    if parser.is_some() {
        *opaque += 1;
    }
    parser
}

/// A [`ParserRegistry`] holding the video parser list (C's global
/// `parser_list[]`), for the shared framework's `av_parser_init` /
/// `av_parser_parse2` / `av_parser_close`.
///
/// This is the video slice of C's single global array; a top-level registry
/// (all codecs) would concatenate the audio/image/video slices in
/// [`C_PARSER_DECL_ORDER`] order.
#[must_use]
pub fn video_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    for parser in parser_list() {
        registry.register(parser);
    }
    registry
}

/// `av_parser_init(codec_id)` against the video parser list: the first
/// registered parser handling `codec_id` (C's global `parser_list[]` scan).
///
/// Convenience wrapper around
/// [`rustmpeg_codec_core::parser::av_parser_init`] with
/// [`video_parser_registry()`]; `None` for `AV_CODEC_ID_NONE` and for codec
/// ids no video parser handles.
#[must_use]
pub fn video_parser_init(codec_id: i32) -> Option<AVCodecParserContext> {
    let registry = video_parser_registry();
    av_parser_init(&registry, codec_id)
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{
        AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_APV, AV_CODEC_ID_AV1, AV_CODEC_ID_AVS2, AV_CODEC_ID_AVS3,
        AV_CODEC_ID_CAVS, AV_CODEC_ID_H264, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO,
        AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_THEORA, AV_CODEC_ID_VP3, AV_CODEC_ID_VP6,
        AV_CODEC_ID_VP6A, AV_CODEC_ID_VP6F,
    };
    use rustmpeg_codec_core::parser::{av_parser_parse2, ParserImpl};

    /// The video slice of the C declaration order, as (extern name, parser
    /// name, primary codec id) triples.
    const VIDEO_PARSERS: &[(&str, &str, i32)] = &[
        ("ff_apv_parser", "apv", AV_CODEC_ID_APV),
        ("ff_av1_parser", "av1", AV_CODEC_ID_AV1),
        ("ff_avs2_parser", "avs2", AV_CODEC_ID_AVS2),
        ("ff_avs3_parser", "avs3", AV_CODEC_ID_AVS3),
        ("ff_cavsvideo_parser", "cavsvideo", AV_CODEC_ID_CAVS),
        ("ff_mpeg4video_parser", "mpeg4video", AV_CODEC_ID_MPEG4),
        ("ff_mpegvideo_parser", "mpegvideo", AV_CODEC_ID_MPEG1VIDEO),
        ("ff_vp3_parser", "vp3", AV_CODEC_ID_VP3),
    ];

    fn descriptors() -> Vec<AVCodecParser> {
        vec![
            ff_apv_parser(),
            ff_av1_parser(),
            ff_avs2_parser(),
            ff_avs3_parser(),
            ff_cavsvideo_parser(),
            ff_mpeg4video_parser(),
            ff_mpegvideo_parser(),
            ff_vp3_parser(),
        ]
    }

    #[test]
    fn c_decl_order_has_69_entries() {
        assert_eq!(C_PARSER_DECL_ORDER.len(), 69);
        // The order is the parsers.c extern order, not alphabetical.
        assert_eq!(C_PARSER_DECL_ORDER[0], "ff_aac_parser");
        assert_eq!(C_PARSER_DECL_ORDER[6], "ff_apv_parser");
        assert_eq!(C_PARSER_DECL_ORDER[11], "ff_cavsvideo_parser");
        assert_eq!(C_PARSER_DECL_ORDER[46], "ff_mpeg4video_parser");
        assert_eq!(C_PARSER_DECL_ORDER[47], "ff_mpegvideo_parser");
        assert_eq!(C_PARSER_DECL_ORDER[61], "ff_vp3_parser");
        assert_eq!(C_PARSER_DECL_ORDER[68], "ff_xwd_parser");
    }

    #[test]
    fn parser_list_matches_c_video_slice() {
        let list = parser_list();
        assert_eq!(list.len(), VIDEO_PARSERS.len());
        for (desc, (extern_name, name, codec_id)) in list.iter().zip(VIDEO_PARSERS) {
            assert_eq!(desc.name, *name, "{extern_name}: name");
            assert!(
                desc.handles(*codec_id),
                "{extern_name}: handles {codec_id}"
            );
        }
        // The video slice appears in C_PARSER_DECL_ORDER in the same relative
        // order as parser_list().
        let positions: Vec<usize> = VIDEO_PARSERS
            .iter()
            .map(|(extern_name, _, _)| {
                C_PARSER_DECL_ORDER
                    .iter()
                    .position(|n| n == extern_name)
                    .expect("extern in C order")
            })
            .collect();
        let mut sorted = positions.clone();
        sorted.sort_unstable();
        assert_eq!(positions, sorted, "video slice must be in C order");
    }

    #[test]
    fn extern_constructors_return_equal_descriptors() {
        // AVCodecParser is Copy and value-comparable by field.
        let a = ff_apv_parser();
        let b = ff_apv_parser();
        assert_eq!(a.name, b.name);
        assert_eq!(a.codec_ids, b.codec_ids);
        // Every constructor is deterministic.
        for (name, desc) in [
            ("apv", ff_apv_parser()),
            ("av1", ff_av1_parser()),
            ("avs2", ff_avs2_parser()),
            ("avs3", ff_avs3_parser()),
            ("cavsvideo", ff_cavsvideo_parser()),
            ("mpeg4video", ff_mpeg4video_parser()),
            ("mpegvideo", ff_mpegvideo_parser()),
            ("vp3", ff_vp3_parser()),
        ] {
            assert_eq!(desc.name, name);
        }
    }

    #[test]
    fn av_parser_iterate_walks_and_terminates() {
        let mut opaque = 0usize;
        let mut names = Vec::new();
        for _ in 0..VIDEO_PARSERS.len() {
            let desc = av_parser_iterate(&mut opaque).expect("parser");
            names.push(desc.name);
        }
        assert_eq!(
            names,
            VIDEO_PARSERS.iter().map(|(_, n, _)| *n).collect::<Vec<_>>()
        );
        // Terminator: None, and the cursor is NOT advanced past the end.
        let at_end = opaque;
        assert!(av_parser_iterate(&mut opaque).is_none());
        assert_eq!(opaque, at_end);
        // Out-of-range cursors are safe (C would index past the NULL term).
        let mut far = usize::MAX;
        assert!(av_parser_iterate(&mut far).is_none());
        // Restarting from 0 replays the list.
        let mut opaque = 0usize;
        assert_eq!(av_parser_iterate(&mut opaque).unwrap().name, "apv");
    }

    #[test]
    fn registry_init_handles_every_video_codec() {
        let registry = video_parser_registry();
        assert_eq!(registry.parsers().len(), VIDEO_PARSERS.len());
        // Every codec id every video parser handles inits to *that* parser.
        for (extern_name, name, _) in VIDEO_PARSERS {
            let desc = descriptors()
                .into_iter()
                .find(|d| d.name == *name)
                .expect("descriptor");
            for &codec_id in &desc.codec_ids {
                if codec_id == AV_CODEC_ID_NONE {
                    continue;
                }
                let s = av_parser_init(&registry, codec_id)
                    .unwrap_or_else(|| panic!("{extern_name}: init {codec_id}"));
                assert_eq!(s.parser.unwrap().name, *name, "{extern_name}: {codec_id}");
                assert!(s.priv_data.is_some(), "{extern_name}: priv_data");
            }
        }
        // The mpegvideo parser handles both MPEG-1 and MPEG-2.
        let s = av_parser_init(&registry, AV_CODEC_ID_MPEG2VIDEO).expect("mpeg2");
        assert_eq!(s.parser.unwrap().name, "mpegvideo");
        // The vp3 parser handles THEORA/VP3/VP6/VP6F/VP6A.
        for codec_id in [
            AV_CODEC_ID_THEORA,
            AV_CODEC_ID_VP3,
            AV_CODEC_ID_VP6,
            AV_CODEC_ID_VP6F,
            AV_CODEC_ID_VP6A,
        ] {
            let s = av_parser_init(&registry, codec_id).expect("vp3 family");
            assert_eq!(s.parser.unwrap().name, "vp3");
        }
    }

    #[test]
    fn registry_init_rejects_unhandled_codec() {
        let registry = video_parser_registry();
        // H264 is not in the video slice (h264_parser is an empty scaffold).
        assert!(av_parser_init(&registry, AV_CODEC_ID_H264).is_none());
        // AV_CODEC_ID_NONE is refused by av_parser_init itself.
        assert!(av_parser_init(&registry, AV_CODEC_ID_NONE).is_none());
        // An audio codec id no video parser handles.
        assert!(av_parser_init(&registry, 0x1000).is_none());
    }

    #[test]
    fn video_parser_init_convenience() {
        let s = video_parser_init(AV_CODEC_ID_APV).expect("apv");
        assert_eq!(s.parser.unwrap().name, "apv");
        assert!(video_parser_init(AV_CODEC_ID_H264).is_none());
        assert!(video_parser_init(AV_CODEC_ID_NONE).is_none());
    }

    #[test]
    fn descriptor_codec_id_lists() {
        // PARSER_CODEC_LIST zero-pads codec_ids[7] with AV_CODEC_ID_NONE.
        assert_eq!(
            ff_apv_parser().codec_ids,
            [AV_CODEC_ID_APV, AV_CODEC_ID_NONE, AV_CODEC_ID_NONE, AV_CODEC_ID_NONE, AV_CODEC_ID_NONE, AV_CODEC_ID_NONE, AV_CODEC_ID_NONE]
        );
        assert_eq!(
            ff_av1_parser().codec_ids[0],
            AV_CODEC_ID_AV1
        );
        assert_eq!(ff_avs2_parser().codec_ids[0], AV_CODEC_ID_AVS2);
        assert_eq!(ff_avs3_parser().codec_ids[0], AV_CODEC_ID_AVS3);
        assert_eq!(ff_cavsvideo_parser().codec_ids[0], AV_CODEC_ID_CAVS);
        assert_eq!(ff_mpeg4video_parser().codec_ids[0], AV_CODEC_ID_MPEG4);
        assert_eq!(
            ff_mpegvideo_parser().codec_ids[..2],
            [AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO]
        );
        assert_eq!(
            ff_vp3_parser().codec_ids[..5],
            [
                AV_CODEC_ID_THEORA,
                AV_CODEC_ID_VP3,
                AV_CODEC_ID_VP6,
                AV_CODEC_ID_VP6F,
                AV_CODEC_ID_VP6A,
            ]
        );
    }

    /// Smoke test: every descriptor's factory produces a working parser that
    /// the shared framework can drive without panicking (garbage in, EOF
    /// flush). The per-parser bit-exact oracles live in the `*_parser` module
    /// tests and `tests/oracle_video_*`.
    #[test]
    fn factories_drive_framework_without_panic() {
        let registry = video_parser_registry();
        let garbage = [0x00u8, 0x00, 0x01, 0xb3, 0x12, 0x34, 0x56, 0x78, 0xff, 0x00];
        for codec_id in [
            AV_CODEC_ID_APV,
            AV_CODEC_ID_AV1,
            AV_CODEC_ID_AVS2,
            AV_CODEC_ID_AVS3,
            AV_CODEC_ID_CAVS,
            AV_CODEC_ID_MPEG4,
            AV_CODEC_ID_MPEG1VIDEO,
            AV_CODEC_ID_THEORA,
        ] {
            let mut s = av_parser_init(&registry, codec_id).expect("init");
            let mut avctx = avcodec_alloc_context3(None);
            avctx.codec_id = codec_id;
            avctx.codec_type = AVMEDIA_TYPE_VIDEO;
            // Whole buffer, then EOF flush; the return must never be an
            // AVERROR_BUG (the framework's codec-id assertions).
            let r = av_parser_parse2(&mut s, &mut avctx, &garbage, 0, 0, 0);
            assert!(r.is_ok(), "codec {codec_id}: {r:?}");
            let r = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0);
            assert!(r.is_ok(), "codec {codec_id} EOF: {r:?}");
        }
    }

    /// The factory behind each descriptor really builds the module's parser
    /// type (the `ParserImpl::codec_id` primary id round-trips).
    #[test]
    fn factory_codec_id_roundtrip() {
        let registry = video_parser_registry();
        for (_, name, codec_id) in VIDEO_PARSERS {
            let desc = registry
                .parsers()
                .iter()
                .find(|d| d.name == *name)
                .expect("descriptor");
            let mut priv_data = (desc.create)();
            assert_eq!(priv_data.codec_id(), *codec_id, "{name}");
            // close() must be a no-op-safe drop for every parser.
            priv_data.close();
        }
    }

    /// `ParserImpl::parse` is reachable through the descriptor factory (the
    /// C `ffparser->parse(s, ...)` call path).
    #[test]
    fn descriptor_factory_parse_path() {
        let desc = ff_mpegvideo_parser();
        let mut s = AVCodecParserContext::new(desc);
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        let mut priv_data = (desc.create)();
        let r = priv_data.parse(&mut s, &mut avctx, &[]);
        assert!(r.is_ok(), "{r:?}");
    }
}
