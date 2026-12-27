//! Provide registration of all codecs for `rustmpeg-codecs-video` - literal
//! port of `libavcodec/allcodecs.c` (FFmpeg release/9.1).
//!
//! # What the C file does
//!
//! `allcodecs.c` declares every `const FFCodec ff_<name>_<encoder|decoder>`
//! the build links, then includes the configure-generated
//! `libavcodec/codec_list.c`:
//!
//! ```c
//! static const FFCodec * const codec_list[] = { &ff_a64multi_encoder, ..., NULL };
//! ```
//!
//! and implements the lookup surface on top of it:
//!
//! * `av_codec_iterate(void **opaque)` - walk `codec_list`;
//! * `remap_deprecated_codec_id(id)` - identity switch (empty since the last
//!   major bump, kept for future deprecations);
//! * `find_codec(id, x)` - first match by id among the encoder/decoder
//!   predicate `x`, **preferring non-experimental codecs**: the first
//!   `AV_CODEC_CAP_EXPERIMENTAL` match is remembered and returned only when
//!   no non-experimental match exists;
//! * `avcodec_find_encoder/decoder(id)` and
//!   `avcodec_find_encoder/decoder_by_name(name)` - the public wrappers
//!   (`find_codec_by_name` does `strcmp`, and returns NULL for a NULL name).
//!
//! # How the codec_list is built here
//!
//! configure computes the list order mechanically
//! (`configure:find_things_extern` + `print_enabled_components`):
//!
//! ```sh
//! ENCODER_LIST=$(find_things_extern encoder FFCodec libavcodec/allcodecs.c)
//! DECODER_LIST=$(find_things_extern decoder FFCodec libavcodec/allcodecs.c)
//! CODEC_LIST="$ENCODER_LIST $DECODER_LIST"
//! ```
//!
//! i.e. **all encoders first, then all decoders**, each group in the source
//! order of the `extern` declarations in `allcodecs.c`, filtered to the
//! components configure enabled. [`CODEC_LIST`] reproduces exactly that
//! order for the components this crate enables: the video and subtitle
//! codecs that have a ported `Decoder`/`Encoder` implementation in this
//! crate (255 entries: 34 encoders, 221 decoders).
//!
//! Each entry is a static [`AVCodec`] descriptor const named after the
//! upstream symbol (`FF_H261_DECODER` for `ff_h261_decoder`), carrying the
//! upstream `name`, `long_name`, media type, `AVCodecID`, capability bits
//! and encoder/decoder kind. The capability values are bit-exact with
//! `libavcodec/codec.h` (`AV_CODEC_CAP_EXPERIMENTAL = 1 << 9`, ...).
//!
//! # Scope (the "enabled components")
//!
//! * **Included**: every video (`AVMEDIA_TYPE_VIDEO`) and subtitle
//!   (`AVMEDIA_TYPE_SUBTITLE`) codec this crate implements. Several Rust
//!   structs serve multiple upstream FFCodec objects (e.g. `HuffyuvDecoder`
//!   backs `huffyuv`/`ffvhuff`/`hymt`, `Sp5xDecoder` backs `sp5x`/`amv`,
//!   `Mpeg12Decoder` backs `mpeg1video`/`mpeg2video`); each upstream object
//!   gets its own descriptor const and list entry, exactly like configure
//!   enables each `CONFIG_*` component separately.
//! * **Excluded** (no ported implementation in this crate): image codecs
//!   (`png`, `bmp`, `gif`, `tiff`, `jpeg2000`, `exr`, ... - they live in
//!   `rustmpeg-codecs-image`), audio codecs (they live in
//!   `rustmpeg-codecs-audio`; the stray audio DSP modules left in this crate
//!   - `ac3dec_float`, `dca_lbr`, `opus_enc`, `dfpwmenc` - are not
//!   registered here), hardware/external-library codecs (`libx264`,
//!   `*_qsv`, `*_nvenc`, `*_vaapi`, `*_v4l2m2m`, `*_mediacodec`, ...),
//!   hwaccel-only decoders, subtitle *encoders*, and the few video codecs
//!   whose Rust module is still an empty scaffold (`rv30`, `rv40`, `rv34`,
//!   `vp7`, `vp6a`, `vc1image`, `wmv3image`, `mpeg4` encoder, `ffv1`
//!   encoder, `snow` encoder, ...).
//!
//! # Rust mapping notes
//!
//! * C returns `const AVCodec *` (a descriptor pointer); the find functions
//!   here return `Option<&'static AVCodec>` from the static list - the same
//!   descriptor-only semantics. Instantiating a live codec is the caller's
//!   job, exactly as `avcodec_alloc_context3` + `avcodec_open2` are in C.
//! * C `int (*x)(const AVCodec *)` predicates map to `fn(&AVCodec) -> bool`
//!   ([`ff_codec_is_encoder`] / [`ff_codec_is_decoder`], the
//!   `codec_internal.h` static inlines). C `int` returns map to `bool`.
//! * C `const char *name` (NULL-able) maps to `Option<&str>`; the `!name`
//!   early-return is the `Option::?`.
//! * C `void **opaque` (a `uintptr_t` index) maps to `&mut usize`.
//! * `av_codec_is_encoder/decoder` (the public `utils.c` API) take
//!   `Option<&AVCodec>` and return false for NULL, like `codec && ...`.
//!
//! # Registration layer
//!
//! C has no runtime registry - `codec_list[]` *is* the registration and the
//! static `FFCodec` callbacks instantiate. This crate's live objects are
//! `Decoder`/`Encoder` trait objects, so [`register_video_codecs`] /
//! [`video_codec_registry`] wire each descriptor to its Rust struct for use
//! with `rustmpeg_codec_core::traits::CodecRegistry` and the core crate's
//! `avcodec_find_decoder/encoder` (which build an `AVCodecHandle`).
//!
//! # Documented limits
//!
//! * Only the ported subset is listed (see Scope); the upstream full build
//!   has ~460 video/subtitle codec objects.
//! * A few parameterized decoders (`Vc1Decoder`, `Mpeg12Decoder`,
//!   `Mpeg12Encoder`, ...) read their `AVCodecID` from
//!   `AVCodecParameters` at `open()` rather than from the constructor, so
//!   *before* `open()` their trait-object `name()`/`codec_id()` may not
//!   match the descriptor. The descriptors returned by the find functions
//!   are always the upstream-correct static ones; the factory layer is for
//!   live decoding, where `open()` fixes the id.
//! * `snowdec.rs` is a duplicate port of `snow.rs`; the list uses
//!   `snow::SnowDecoder` (the `lib.rs` re-export).
//! * `h263p` shares the H.263 decoder core (`h263.rs` documents
//!   `AV_CODEC_ID_H263`/`AV_CODEC_ID_H263P` support); the descriptor carries
//!   the upstream `h263p` id while the Rust struct self-reports `h263`.
//! * `vp6a`, `vc1image`, `wmv3image` have no Rust constructor and are not
//!   listed.
//!
//! # Traps
//!
//! * `find_codec` returns the first **non-experimental** match, not the
//!   first match: among video encoders only `avui` and `pdv` are
//!   `AV_CODEC_CAP_EXPERIMENTAL` (release/9.1), so
//!   `avcodec_find_encoder(AV_CODEC_ID_AVUI)` returns the experimental
//!   `avui` encoder via the fallback path.
//! * `find_codec_by_name` is case-sensitive exact `strcmp` and filters by
//!   kind: an encoder name never matches a decoder lookup.
//! * `remap_deprecated_codec_id` is currently the identity, but it is a
//!   real indirection point (do not inline it away - upstream fills it in
//!   over time).
//! * The C list is NULL-terminated; the Rust slice is not (length-bounded).

use rustmpeg_codec_core::avcodec::{AVCodec, AVCodecKind};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::{CodecRegistry, Decoder, Encoder};

// ===========================================================================
// AV_CODEC_CAP_* (libavcodec/codec.h) - the capability bits the ported
// codecs use, plus AV_CODEC_CAP_EXPERIMENTAL (read by find_codec).
// Values are bit-exact with codec.h; bits 3,4,7,8,11 are unused upstream.
// ===========================================================================
pub const AV_CODEC_CAP_DRAW_HORIZ_BAND: i32 = 1 << 0;
pub const AV_CODEC_CAP_DR1: i32 = 1 << 1;
pub const AV_CODEC_CAP_ENCODER_RECONF: i32 = 1 << 2;
pub const AV_CODEC_CAP_DELAY: i32 = 1 << 5;
pub const AV_CODEC_CAP_SMALL_LAST_FRAME: i32 = 1 << 6;
pub const AV_CODEC_CAP_EXPERIMENTAL: i32 = 1 << 9;
pub const AV_CODEC_CAP_CHANNEL_CONF: i32 = 1 << 10;
pub const AV_CODEC_CAP_FRAME_THREADS: i32 = 1 << 12;
pub const AV_CODEC_CAP_SLICE_THREADS: i32 = 1 << 13;
pub const AV_CODEC_CAP_PARAM_CHANGE: i32 = 1 << 14;
pub const AV_CODEC_CAP_OTHER_THREADS: i32 = 1 << 15;
pub const AV_CODEC_CAP_VARIABLE_FRAME_SIZE: i32 = 1 << 16;
pub const AV_CODEC_CAP_AVOID_PROBING: i32 = 1 << 17;
pub const AV_CODEC_CAP_HARDWARE: i32 = 1 << 18;
pub const AV_CODEC_CAP_HYBRID: i32 = 1 << 19;
pub const AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE: i32 = 1 << 20;
pub const AV_CODEC_CAP_ENCODER_FLUSH: i32 = 1 << 21;
pub const AV_CODEC_CAP_ENCODER_RECON_FRAME: i32 = 1 << 22;

// ===========================================================================
// extern const FFCodec ff_<name>_<encoder|decoder>;
//
// One AVCodec descriptor per upstream FFCodec object that this crate has a
// ported implementation for, in upstream codec_list.c order (configure
// print_enabled_components: ENCODER_LIST then DECODER_LIST, each in
// allcodecs.c extern order). The C extern declarations live in allcodecs.c;
// the definitions live in each codec's .c file - here both are collapsed
// into the descriptor const below (the crate's codec modules carry the
// callbacks, not the static descriptor).
// ===========================================================================
/// `ff_a64multi_encoder` (libavcodec/a64multienc.c).
pub const FF_A64MULTI_ENCODER: AVCodec = AVCodec {
    name: "a64multi",
    long_name: "Multicolor charset for Commodore 64",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_A64_MULTI,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Encoder,
};
/// `ff_a64multi5_encoder` (libavcodec/a64multienc.c).
pub const FF_A64MULTI5_ENCODER: AVCodec = AVCodec {
    name: "a64multi5",
    long_name: "Multicolor charset for Commodore 64, extended with 5th color (colram)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_A64_MULTI5,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Encoder,
};
/// `ff_avrp_encoder` (libavcodec/r210enc.c).
pub const FF_AVRP_ENCODER: AVCodec = AVCodec {
    name: "avrp",
    long_name: "Avid 1:1 10-bit RGB Packer",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AVRP,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_avui_encoder` (libavcodec/avuienc.c).
pub const FF_AVUI_ENCODER: AVCodec = AVCodec {
    name: "avui",
    long_name: "Avid Meridien Uncompressed",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AVUI,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_EXPERIMENTAL | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_bitpacked_encoder` (libavcodec/bitpacked_enc.c).
pub const FF_BITPACKED_ENCODER: AVCodec = AVCodec {
    name: "bitpacked",
    long_name: "Bitpacked",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BITPACKED,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_cfhd_encoder` (libavcodec/cfhdenc.c).
pub const FF_CFHD_ENCODER: AVCodec = AVCodec {
    name: "cfhd",
    long_name: "GoPro CineForm HD",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CFHD,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_cinepak_encoder` (libavcodec/cinepakenc.c).
pub const FF_CINEPAK_ENCODER: AVCodec = AVCodec {
    name: "cinepak",
    long_name: "Cinepak",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CINEPAK,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_cljr_encoder` (libavcodec/cljrenc.c).
pub const FF_CLJR_ENCODER: AVCodec = AVCodec {
    name: "cljr",
    long_name: "Cirrus Logic AccuPak",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CLJR,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_dvvideo_encoder` (libavcodec/dvenc.c).
pub const FF_DVVIDEO_ENCODER: AVCodec = AVCodec {
    name: "dvvideo",
    long_name: "DV (Digital Video)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DVVIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_ffvhuff_encoder` (libavcodec/huffyuvenc.c).
pub const FF_FFVHUFF_ENCODER: AVCodec = AVCodec {
    name: "ffvhuff",
    long_name: "Huffyuv FFmpeg variant",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FFVHUFF,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_h261_encoder` (libavcodec/h261enc.c).
pub const FF_H261_ENCODER: AVCodec = AVCodec {
    name: "h261",
    long_name: "H.261",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_H261,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_huffyuv_encoder` (libavcodec/huffyuvenc.c).
pub const FF_HUFFYUV_ENCODER: AVCodec = AVCodec {
    name: "huffyuv",
    long_name: "Huffyuv / HuffYUV",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HUFFYUV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_mjpeg_encoder` (libavcodec/mjpegenc.c).
pub const FF_MJPEG_ENCODER: AVCodec = AVCodec {
    name: "mjpeg",
    long_name: "MJPEG (Motion JPEG)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MJPEG,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_mpeg1video_encoder` (libavcodec/mpeg12enc.c).
pub const FF_MPEG1VIDEO_ENCODER: AVCodec = AVCodec {
    name: "mpeg1video",
    long_name: "MPEG-1 video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MPEG1VIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_mpeg2video_encoder` (libavcodec/mpeg12enc.c).
pub const FF_MPEG2VIDEO_ENCODER: AVCodec = AVCodec {
    name: "mpeg2video",
    long_name: "MPEG-2 video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MPEG2VIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_msrle_encoder` (libavcodec/msrleenc.c).
pub const FF_MSRLE_ENCODER: AVCodec = AVCodec {
    name: "msrle",
    long_name: "Microsoft RLE",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSRLE,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Encoder,
};
/// `ff_msvideo1_encoder` (libavcodec/msvideo1enc.c).
pub const FF_MSVIDEO1_ENCODER: AVCodec = AVCodec {
    name: "msvideo1",
    long_name: "Microsoft Video-1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSVIDEO1,
    capabilities: AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_pdv_encoder` (libavcodec/pdvenc.c).
pub const FF_PDV_ENCODER: AVCodec = AVCodec {
    name: "pdv",
    long_name: "PDV (PlayDate Video)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PDV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE | AV_CODEC_CAP_EXPERIMENTAL,
    kind: AVCodecKind::Encoder,
};
/// `ff_prores_ks_encoder` (libavcodec/proresenc_kostya.c).
pub const FF_PRORES_KS_ENCODER: AVCodec = AVCodec {
    name: "prores_ks",
    long_name: "Apple ProRes (iCodec Pro)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PRORES,
    capabilities: AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_r10k_encoder` (libavcodec/r210enc.c).
pub const FF_R10K_ENCODER: AVCodec = AVCodec {
    name: "r10k",
    long_name: "AJA Kona 10-bit RGB Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_R10K,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_r210_encoder` (libavcodec/r210enc.c).
pub const FF_R210_ENCODER: AVCodec = AVCodec {
    name: "r210",
    long_name: "Uncompressed RGB 10-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_R210,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_rawvideo_encoder` (libavcodec/rawenc.c).
pub const FF_RAWVIDEO_ENCODER: AVCodec = AVCodec {
    name: "rawvideo",
    long_name: "raw video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RAWVIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE | AV_CODEC_CAP_PARAM_CHANGE,
    kind: AVCodecKind::Encoder,
};
/// `ff_roq_encoder` (libavcodec/roqvideoenc.c).
pub const FF_ROQ_ENCODER: AVCodec = AVCodec {
    name: "roqvideo",
    long_name: "id RoQ video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ROQ,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_rpza_encoder` (libavcodec/rpzaenc.c).
pub const FF_RPZA_ENCODER: AVCodec = AVCodec {
    name: "rpza",
    long_name: "QuickTime video (RPZA)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RPZA,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_smc_encoder` (libavcodec/smcenc.c).
pub const FF_SMC_ENCODER: AVCodec = AVCodec {
    name: "smc",
    long_name: "QuickTime Graphics (SMC)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SMC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_speedhq_encoder` (libavcodec/speedhqenc.c).
pub const FF_SPEEDHQ_ENCODER: AVCodec = AVCodec {
    name: "speedhq",
    long_name: "NewTek SpeedHQ",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SPEEDHQ,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_svq1_encoder` (libavcodec/svq1enc.c).
pub const FF_SVQ1_ENCODER: AVCodec = AVCodec {
    name: "svq1",
    long_name: "Sorenson Vector Quantizer 1 / Sorenson Video 1 / SVQ1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SVQ1,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_targa_encoder` (libavcodec/targaenc.c).
pub const FF_TARGA_ENCODER: AVCodec = AVCodec {
    name: "targa",
    long_name: "Truevision Targa image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TARGA,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_utvideo_encoder` (libavcodec/utvideoenc.c).
pub const FF_UTVIDEO_ENCODER: AVCodec = AVCodec {
    name: "utvideo",
    long_name: "Ut Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_UTVIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_v210_encoder` (libavcodec/v210enc.c).
pub const FF_V210_ENCODER: AVCodec = AVCodec {
    name: "v210",
    long_name: "Uncompressed 4:2:2 10-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_V210,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_wrapped_avframe_encoder` (libavcodec/wrapped_avframe.c).
pub const FF_WRAPPED_AVFRAME_ENCODER: AVCodec = AVCodec {
    name: "wrapped_avframe",
    long_name: "AVFrame to AVPacket passthrough",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WRAPPED_AVFRAME,
    capabilities: AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE | AV_CODEC_CAP_PARAM_CHANGE,
    kind: AVCodecKind::Encoder,
};
/// `ff_y41p_encoder` (libavcodec/y41penc.c).
pub const FF_Y41P_ENCODER: AVCodec = AVCodec {
    name: "y41p",
    long_name: "Uncompressed YUV 4:1:1 12-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_Y41P,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_zmbv_encoder` (libavcodec/zmbvenc.c).
pub const FF_ZMBV_ENCODER: AVCodec = AVCodec {
    name: "zmbv",
    long_name: "Zip Motion Blocks Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ZMBV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    kind: AVCodecKind::Encoder,
};
/// `ff_vnull_encoder` (libavcodec/null.c).
pub const FF_VNULL_ENCODER: AVCodec = AVCodec {
    name: "vnull",
    long_name: "null video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VNULL,
    capabilities: AV_CODEC_CAP_PARAM_CHANGE,
    kind: AVCodecKind::Encoder,
};
/// `ff_aasc_decoder` (libavcodec/aasc.c).
pub const FF_AASC_DECODER: AVCodec = AVCodec {
    name: "aasc",
    long_name: "Autodesk RLE",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AASC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_aic_decoder` (libavcodec/aic.c).
pub const FF_AIC_DECODER: AVCodec = AVCodec {
    name: "aic",
    long_name: "Apple Intermediate Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AIC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_alias_pix_decoder` (libavcodec/aliaspixdec.c).
pub const FF_ALIAS_PIX_DECODER: AVCodec = AVCodec {
    name: "alias_pix",
    long_name: "Alias/Wavefront PIX image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ALIAS_PIX,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_agm_decoder` (libavcodec/agm.c).
pub const FF_AGM_DECODER: AVCodec = AVCodec {
    name: "agm",
    long_name: "Amuse Graphics Movie",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AGM,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_amv_decoder` (libavcodec/sp5xdec.c).
pub const FF_AMV_DECODER: AVCodec = AVCodec {
    name: "amv",
    long_name: "AMV Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AMV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_anm_decoder` (libavcodec/anm.c).
pub const FF_ANM_DECODER: AVCodec = AVCodec {
    name: "anm",
    long_name: "Deluxe Paint Animation",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ANM,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_ansi_decoder` (libavcodec/ansi.c).
pub const FF_ANSI_DECODER: AVCodec = AVCodec {
    name: "ansi",
    long_name: "ASCII/ANSI art",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ANSI,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_apv_decoder` (libavcodec/apv_decode.c).
pub const FF_APV_DECODER: AVCodec = AVCodec {
    name: "apv",
    long_name: "Advanced Professional Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_APV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_arbc_decoder` (libavcodec/arbc.c).
pub const FF_ARBC_DECODER: AVCodec = AVCodec {
    name: "arbc",
    long_name: "Gryphon's Anim Compressor",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ARBC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_argo_decoder` (libavcodec/argo.c).
pub const FF_ARGO_DECODER: AVCodec = AVCodec {
    name: "argo",
    long_name: "Argonaut Games Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ARGO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_asv1_decoder` (libavcodec/asvdec.c).
pub const FF_ASV1_DECODER: AVCodec = AVCodec {
    name: "asv1",
    long_name: "ASUS V1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ASV1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_asv2_decoder` (libavcodec/asvdec.c).
pub const FF_ASV2_DECODER: AVCodec = AVCodec {
    name: "asv2",
    long_name: "ASUS V2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ASV2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_aura_decoder` (libavcodec/cyuv.c).
pub const FF_AURA_DECODER: AVCodec = AVCodec {
    name: "aura",
    long_name: "Auravision AURA",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AURA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_aura2_decoder` (libavcodec/aura.c).
pub const FF_AURA2_DECODER: AVCodec = AVCodec {
    name: "aura2",
    long_name: "Auravision Aura 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AURA2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_avrp_decoder` (libavcodec/r210dec.c).
pub const FF_AVRP_DECODER: AVCodec = AVCodec {
    name: "avrp",
    long_name: "Avid 1:1 10-bit RGB Packer",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AVRP,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_avrn_decoder` (libavcodec/avrndec.c).
pub const FF_AVRN_DECODER: AVCodec = AVCodec {
    name: "avrn",
    long_name: "Avid AVI Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AVRN,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_avs_decoder` (libavcodec/avs.c).
pub const FF_AVS_DECODER: AVCodec = AVCodec {
    name: "avs",
    long_name: "AVS (Audio Video Standard) video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AVS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_avui_decoder` (libavcodec/avuidec.c).
pub const FF_AVUI_DECODER: AVCodec = AVCodec {
    name: "avui",
    long_name: "Avid Meridien Uncompressed",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AVUI,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_bethsoftvid_decoder` (libavcodec/bethsoftvideo.c).
pub const FF_BETHSOFTVID_DECODER: AVCodec = AVCodec {
    name: "bethsoftvid",
    long_name: "Bethesda VID video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BETHSOFTVID,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_bfi_decoder` (libavcodec/bfi.c).
pub const FF_BFI_DECODER: AVCodec = AVCodec {
    name: "bfi",
    long_name: "Brute Force & Ignorance",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BFI,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_bink_decoder` (libavcodec/bink.c).
pub const FF_BINK_DECODER: AVCodec = AVCodec {
    name: "binkvideo",
    long_name: "Bink video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BINKVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_bitpacked_decoder` (libavcodec/bitpacked_dec.c).
pub const FF_BITPACKED_DECODER: AVCodec = AVCodec {
    name: "bitpacked",
    long_name: "Bitpacked",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BITPACKED,
    capabilities: AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_bmv_video_decoder` (libavcodec/bmvvideo.c).
pub const FF_BMV_VIDEO_DECODER: AVCodec = AVCodec {
    name: "bmv_video",
    long_name: "Discworld II BMV video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BMV_VIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_c93_decoder` (libavcodec/c93.c).
pub const FF_C93_DECODER: AVCodec = AVCodec {
    name: "c93",
    long_name: "Interplay C93",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_C93,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_cavs_decoder` (libavcodec/cavsdec.c).
pub const FF_CAVS_DECODER: AVCodec = AVCodec {
    name: "cavs",
    long_name: "Chinese AVS (Audio Video Standard) (AVS1-P2, JiZhun profile)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CAVS,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_cdgraphics_decoder` (libavcodec/cdgraphics.c).
pub const FF_CDGRAPHICS_DECODER: AVCodec = AVCodec {
    name: "cdgraphics",
    long_name: "CD Graphics video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CDGRAPHICS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_cdtoons_decoder` (libavcodec/cdtoons.c).
pub const FF_CDTOONS_DECODER: AVCodec = AVCodec {
    name: "cdtoons",
    long_name: "CDToons video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CDTOONS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_cdxl_decoder` (libavcodec/cdxl.c).
pub const FF_CDXL_DECODER: AVCodec = AVCodec {
    name: "cdxl",
    long_name: "Commodore CDXL video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CDXL,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_cfhd_decoder` (libavcodec/cfhd.c).
pub const FF_CFHD_DECODER: AVCodec = AVCodec {
    name: "cfhd",
    long_name: "GoPro CineForm HD",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CFHD,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_cinepak_decoder` (libavcodec/cinepak.c).
pub const FF_CINEPAK_DECODER: AVCodec = AVCodec {
    name: "cinepak",
    long_name: "Cinepak",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CINEPAK,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_clearvideo_decoder` (libavcodec/clearvideo.c).
pub const FF_CLEARVIDEO_DECODER: AVCodec = AVCodec {
    name: "clearvideo",
    long_name: "Iterated Systems ClearVideo",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CLEARVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_cljr_decoder` (libavcodec/cljrdec.c).
pub const FF_CLJR_DECODER: AVCodec = AVCodec {
    name: "cljr",
    long_name: "Cirrus Logic AccuPak",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CLJR,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_cllc_decoder` (libavcodec/cllc.c).
pub const FF_CLLC_DECODER: AVCodec = AVCodec {
    name: "cllc",
    long_name: "Canopus Lossless Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CLLC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_cscd_decoder` (libavcodec/cscd.c).
pub const FF_CSCD_DECODER: AVCodec = AVCodec {
    name: "camstudio",
    long_name: "CamStudio",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CSCD,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_dds_decoder` (libavcodec/dds.c).
pub const FF_DDS_DECODER: AVCodec = AVCodec {
    name: "dds",
    long_name: "DirectDraw Surface image decoder",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DDS,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_dfa_decoder` (libavcodec/dfa.c).
pub const FF_DFA_DECODER: AVCodec = AVCodec {
    name: "dfa",
    long_name: "Chronomaster DFA",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DFA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_dirac_decoder` (libavcodec/diracdec.c).
pub const FF_DIRAC_DECODER: AVCodec = AVCodec {
    name: "dirac",
    long_name: "BBC Dirac VC-2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DIRAC,
    capabilities: AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_dnxhd_decoder` (libavcodec/dnxhddec.c).
pub const FF_DNXHD_DECODER: AVCodec = AVCodec {
    name: "dnxhd",
    long_name: "VC3/DNxHD",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DNXHD,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_dsicinvideo_decoder` (libavcodec/dsicinvideo.c).
pub const FF_DSICINVIDEO_DECODER: AVCodec = AVCodec {
    name: "dsicinvideo",
    long_name: "Delphine Software International CIN video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DSICINVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_dvvideo_decoder` (libavcodec/dvdec.c).
pub const FF_DVVIDEO_DECODER: AVCodec = AVCodec {
    name: "dvvideo",
    long_name: "DV (Digital Video)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DVVIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_dxa_decoder` (libavcodec/dxa.c).
pub const FF_DXA_DECODER: AVCodec = AVCodec {
    name: "dxa",
    long_name: "Feeble Files/ScummVM DXA",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DXA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_dxv_decoder` (libavcodec/dxv.c).
pub const FF_DXV_DECODER: AVCodec = AVCodec {
    name: "dxv",
    long_name: "Resolume DXV",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_DXV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_eacmv_decoder` (libavcodec/eacmv.c).
pub const FF_EACMV_DECODER: AVCodec = AVCodec {
    name: "eacmv",
    long_name: "Electronic Arts CMV video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_CMV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_eamad_decoder` (libavcodec/eamad.c).
pub const FF_EAMAD_DECODER: AVCodec = AVCodec {
    name: "eamad",
    long_name: "Electronic Arts Madcow Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MAD,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_eatgq_decoder` (libavcodec/eatgq.c).
pub const FF_EATGQ_DECODER: AVCodec = AVCodec {
    name: "eatgq",
    long_name: "Electronic Arts TGQ video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TGQ,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_eatgv_decoder` (libavcodec/eatgv.c).
pub const FF_EATGV_DECODER: AVCodec = AVCodec {
    name: "eatgv",
    long_name: "Electronic Arts TGV video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TGV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_eatqi_decoder` (libavcodec/eatqi.c).
pub const FF_EATQI_DECODER: AVCodec = AVCodec {
    name: "eatqi",
    long_name: "Electronic Arts TQI Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TQI,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_eightbps_decoder` (libavcodec/8bps.c).
pub const FF_EIGHTBPS_DECODER: AVCodec = AVCodec {
    name: "8bps",
    long_name: "QuickTime 8BPS video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_8BPS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_escape124_decoder` (libavcodec/escape124.c).
pub const FF_ESCAPE124_DECODER: AVCodec = AVCodec {
    name: "escape124",
    long_name: "Escape 124",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ESCAPE124,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_escape130_decoder` (libavcodec/escape130.c).
pub const FF_ESCAPE130_DECODER: AVCodec = AVCodec {
    name: "escape130",
    long_name: "Escape 130",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ESCAPE130,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_ffv1_decoder` (libavcodec/ffv1dec.c).
pub const FF_FFV1_DECODER: AVCodec = AVCodec {
    name: "ffv1",
    long_name: "FFmpeg video codec #1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FFV1,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_ffvhuff_decoder` (libavcodec/huffyuvdec.c).
pub const FF_FFVHUFF_DECODER: AVCodec = AVCodec {
    name: "ffvhuff",
    long_name: "Huffyuv FFmpeg variant",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FFVHUFF,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_fits_decoder` (libavcodec/fitsdec.c).
pub const FF_FITS_DECODER: AVCodec = AVCodec {
    name: "fits",
    long_name: "Flexible Image Transport System",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FITS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_flashsv_decoder` (libavcodec/flashsv.c).
pub const FF_FLASHSV_DECODER: AVCodec = AVCodec {
    name: "flashsv",
    long_name: "Flash Screen Video v1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FLASHSV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_flashsv2_decoder` (libavcodec/flashsv.c).
pub const FF_FLASHSV2_DECODER: AVCodec = AVCodec {
    name: "flashsv2",
    long_name: "Flash Screen Video v2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FLASHSV2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_flic_decoder` (libavcodec/flicvideo.c).
pub const FF_FLIC_DECODER: AVCodec = AVCodec {
    name: "flic",
    long_name: "Autodesk Animator Flic video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FLIC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_flv_decoder` (libavcodec/flvdec.c).
pub const FF_FLV_DECODER: AVCodec = AVCodec {
    name: "flv",
    long_name: "FLV / Sorenson Spark / Sorenson H.263 (Flash Video)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FLV1,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_fmvc_decoder` (libavcodec/fmvc.c).
pub const FF_FMVC_DECODER: AVCodec = AVCodec {
    name: "fmvc",
    long_name: "FM Screen Capture Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FMVC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_fourxm_decoder` (libavcodec/4xm.c).
pub const FF_FOURXM_DECODER: AVCodec = AVCodec {
    name: "4xm",
    long_name: "4X Movie",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_4XM,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_fraps_decoder` (libavcodec/fraps.c).
pub const FF_FRAPS_DECODER: AVCodec = AVCodec {
    name: "fraps",
    long_name: "Fraps",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FRAPS,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_frwu_decoder` (libavcodec/frwu.c).
pub const FF_FRWU_DECODER: AVCodec = AVCodec {
    name: "frwu",
    long_name: "Forward Uncompressed",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_FRWU,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_g2m_decoder` (libavcodec/g2meet.c).
pub const FF_G2M_DECODER: AVCodec = AVCodec {
    name: "g2m",
    long_name: "Go2Meeting",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_G2M,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_gdv_decoder` (libavcodec/gdv.c).
pub const FF_GDV_DECODER: AVCodec = AVCodec {
    name: "gdv",
    long_name: "Gremlin Digital Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_GDV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_gem_decoder` (libavcodec/gemdec.c).
pub const FF_GEM_DECODER: AVCodec = AVCodec {
    name: "gem",
    long_name: "GEM Raster image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_GEM,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_h261_decoder` (libavcodec/h261dec.c).
pub const FF_H261_DECODER: AVCodec = AVCodec {
    name: "h261",
    long_name: "H.261",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_H261,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_h263i_decoder` (libavcodec/intelh263dec.c).
pub const FF_H263I_DECODER: AVCodec = AVCodec {
    name: "h263i",
    long_name: "Intel H.263",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_H263I,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_h263p_decoder` (libavcodec/h263dec.c).
pub const FF_H263P_DECODER: AVCodec = AVCodec {
    name: "h263p",
    long_name: "H.263 / H.263-1996, H.263+ / H.263-1998 / H.263 version 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_H263P,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_h264_decoder` (libavcodec/h264dec.c).
pub const FF_H264_DECODER: AVCodec = AVCodec {
    name: "h264",
    long_name: "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_H264,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_hap_decoder` (libavcodec/hapdec.c).
pub const FF_HAP_DECODER: AVCodec = AVCodec {
    name: "hap",
    long_name: "Vidvox Hap",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HAP,
    capabilities: AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_hevc_decoder` (libavcodec/hevc/hevcdec.c).
pub const FF_HEVC_DECODER: AVCodec = AVCodec {
    name: "hevc",
    long_name: "HEVC (High Efficiency Video Coding)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HEVC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_hnm4_video_decoder` (libavcodec/hnm4video.c).
pub const FF_HNM4_VIDEO_DECODER: AVCodec = AVCodec {
    name: "hnm4video",
    long_name: "HNM 4 video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HNM4_VIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_hq_hqa_decoder` (libavcodec/hq_hqa.c).
pub const FF_HQ_HQA_DECODER: AVCodec = AVCodec {
    name: "hq_hqa",
    long_name: "Canopus HQ/HQA",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HQ_HQA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_hqx_decoder` (libavcodec/hqx.c).
pub const FF_HQX_DECODER: AVCodec = AVCodec {
    name: "hqx",
    long_name: "Canopus HQX",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HQX,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_huffyuv_decoder` (libavcodec/huffyuvdec.c).
pub const FF_HUFFYUV_DECODER: AVCodec = AVCodec {
    name: "huffyuv",
    long_name: "Huffyuv / HuffYUV",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HUFFYUV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_hymt_decoder` (libavcodec/huffyuvdec.c).
pub const FF_HYMT_DECODER: AVCodec = AVCodec {
    name: "hymt",
    long_name: "HuffYUV MT",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_HYMT,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_idcin_decoder` (libavcodec/idcinvideo.c).
pub const FF_IDCIN_DECODER: AVCodec = AVCodec {
    name: "idcinvideo",
    long_name: "id Quake II CIN video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_IDCIN,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_imm6_decoder` (libavcodec/imm6.c).
pub const FF_IMM6_DECODER: AVCodec = AVCodec {
    name: "imm6",
    long_name: "Infinity IMM6",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_IMM6,
    capabilities: AV_CODEC_CAP_DELAY | AV_CODEC_CAP_OTHER_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_indeo2_decoder` (libavcodec/indeo2.c).
pub const FF_INDEO2_DECODER: AVCodec = AVCodec {
    name: "indeo2",
    long_name: "Intel Indeo 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_INDEO2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_indeo3_decoder` (libavcodec/indeo3.c).
pub const FF_INDEO3_DECODER: AVCodec = AVCodec {
    name: "indeo3",
    long_name: "Intel Indeo 3",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_INDEO3,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_indeo4_decoder` (libavcodec/indeo4.c).
pub const FF_INDEO4_DECODER: AVCodec = AVCodec {
    name: "indeo4",
    long_name: "Intel Indeo Video Interactive 4",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_INDEO4,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_indeo5_decoder` (libavcodec/indeo5.c).
pub const FF_INDEO5_DECODER: AVCodec = AVCodec {
    name: "indeo5",
    long_name: "Intel Indeo Video Interactive 5",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_INDEO5,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_interplay_video_decoder` (libavcodec/interplayvideo.c).
pub const FF_INTERPLAY_VIDEO_DECODER: AVCodec = AVCodec {
    name: "interplayvideo",
    long_name: "Interplay MVE video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_INTERPLAY_VIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_PARAM_CHANGE,
    kind: AVCodecKind::Decoder,
};
/// `ff_jpegls_decoder` (libavcodec/jpeglsdec.c).
pub const FF_JPEGLS_DECODER: AVCodec = AVCodec {
    name: "jpegls",
    long_name: "JPEG-LS",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_JPEGLS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_jv_decoder` (libavcodec/jvdec.c).
pub const FF_JV_DECODER: AVCodec = AVCodec {
    name: "jv",
    long_name: "Bitmap Brothers JV video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_JV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_kgv1_decoder` (libavcodec/kgv1dec.c).
pub const FF_KGV1_DECODER: AVCodec = AVCodec {
    name: "kgv1",
    long_name: "Kega Game Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_KGV1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_kmvc_decoder` (libavcodec/kmvc.c).
pub const FF_KMVC_DECODER: AVCodec = AVCodec {
    name: "kmvc",
    long_name: "Karl Morton's video codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_KMVC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_lagarith_decoder` (libavcodec/lagarith.c).
pub const FF_LAGARITH_DECODER: AVCodec = AVCodec {
    name: "lagarith",
    long_name: "Lagarith lossless",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_LAGARITH,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_lead_decoder` (libavcodec/leaddec.c).
pub const FF_LEAD_DECODER: AVCodec = AVCodec {
    name: "lead",
    long_name: "LEAD MCMP",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_LEAD,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_loco_decoder` (libavcodec/loco.c).
pub const FF_LOCO_DECODER: AVCodec = AVCodec {
    name: "loco",
    long_name: "LOCO",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_LOCO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_lscr_decoder` (libavcodec/lscrdec.c).
pub const FF_LSCR_DECODER: AVCodec = AVCodec {
    name: "lscr",
    long_name: "LEAD Screen Capture",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_LSCR,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_m101_decoder` (libavcodec/m101.c).
pub const FF_M101_DECODER: AVCodec = AVCodec {
    name: "m101",
    long_name: "Matrox Uncompressed SD",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_M101,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_magicyuv_decoder` (libavcodec/magicyuv.c).
pub const FF_MAGICYUV_DECODER: AVCodec = AVCodec {
    name: "magicyuv",
    long_name: "MagicYUV video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MAGICYUV,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_mdec_decoder` (libavcodec/mdec.c).
pub const FF_MDEC_DECODER: AVCodec = AVCodec {
    name: "mdec",
    long_name: "Sony PlayStation MDEC (Motion DECoder)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MDEC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_mimic_decoder` (libavcodec/mimic.c).
pub const FF_MIMIC_DECODER: AVCodec = AVCodec {
    name: "mimic",
    long_name: "Mimic",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MIMIC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_mjpeg_decoder` (libavcodec/mjpegdec.c).
pub const FF_MJPEG_DECODER: AVCodec = AVCodec {
    name: "mjpeg",
    long_name: "MJPEG (Motion JPEG)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MJPEG,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mjpegb_decoder` (libavcodec/mjpegbdec.c).
pub const FF_MJPEGB_DECODER: AVCodec = AVCodec {
    name: "mjpegb",
    long_name: "Apple MJPEG-B",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MJPEGB,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mmvideo_decoder` (libavcodec/mmvideo.c).
pub const FF_MMVIDEO_DECODER: AVCodec = AVCodec {
    name: "mmvideo",
    long_name: "American Laser Games MM Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MMVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mobiclip_decoder` (libavcodec/mobiclip.c).
pub const FF_MOBICLIP_DECODER: AVCodec = AVCodec {
    name: "mobiclip",
    long_name: "MobiClip Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MOBICLIP,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_motionpixels_decoder` (libavcodec/motionpixels.c).
pub const FF_MOTIONPIXELS_DECODER: AVCodec = AVCodec {
    name: "motionpixels",
    long_name: "Motion Pixels video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MOTIONPIXELS,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mpeg1video_decoder` (libavcodec/mpeg12dec.c).
pub const FF_MPEG1VIDEO_DECODER: AVCodec = AVCodec {
    name: "mpeg1video",
    long_name: "MPEG-1 video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MPEG1VIDEO,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_mpeg2video_decoder` (libavcodec/mpeg12dec.c).
pub const FF_MPEG2VIDEO_DECODER: AVCodec = AVCodec {
    name: "mpeg2video",
    long_name: "MPEG-2 video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MPEG2VIDEO,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_mpeg4_decoder` (libavcodec/mpeg4videodec.c).
pub const FF_MPEG4_DECODER: AVCodec = AVCodec {
    name: "mpeg4",
    long_name: "MPEG-4 part 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MPEG4,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_msa1_decoder` (libavcodec/mss3.c).
pub const FF_MSA1_DECODER: AVCodec = AVCodec {
    name: "msa1",
    long_name: "MS ATC Screen",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSA1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mscc_decoder` (libavcodec/mscc.c).
pub const FF_MSCC_DECODER: AVCodec = AVCodec {
    name: "mscc",
    long_name: "Mandsoft Screen Capture Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSCC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_msmpeg4v1_decoder` (libavcodec/msmpeg4dec.c).
pub const FF_MSMPEG4V1_DECODER: AVCodec = AVCodec {
    name: "msmpeg4v1",
    long_name: "MPEG-4 part 2 Microsoft variant version 1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSMPEG4V1,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_msmpeg4v2_decoder` (libavcodec/msmpeg4dec.c).
pub const FF_MSMPEG4V2_DECODER: AVCodec = AVCodec {
    name: "msmpeg4v2",
    long_name: "MPEG-4 part 2 Microsoft variant version 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSMPEG4V2,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_msmpeg4v3_decoder` (libavcodec/msmpeg4dec.c).
pub const FF_MSMPEG4V3_DECODER: AVCodec = AVCodec {
    name: "msmpeg4",
    long_name: "MPEG-4 part 2 Microsoft variant version 3",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSMPEG4V3,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_msp2_decoder` (libavcodec/msp2dec.c).
pub const FF_MSP2_DECODER: AVCodec = AVCodec {
    name: "msp2",
    long_name: "Microsoft Paint (MSP) version 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSP2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_msrle_decoder` (libavcodec/msrle.c).
pub const FF_MSRLE_DECODER: AVCodec = AVCodec {
    name: "msrle",
    long_name: "Microsoft RLE",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSRLE,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mss1_decoder` (libavcodec/mss1.c).
pub const FF_MSS1_DECODER: AVCodec = AVCodec {
    name: "mss1",
    long_name: "MS Screen 1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSS1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mss2_decoder` (libavcodec/mss2.c).
pub const FF_MSS2_DECODER: AVCodec = AVCodec {
    name: "mss2",
    long_name: "MS Windows Media Video V9 Screen",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSS2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_msvideo1_decoder` (libavcodec/msvideo1.c).
pub const FF_MSVIDEO1_DECODER: AVCodec = AVCodec {
    name: "msvideo1",
    long_name: "Microsoft Video 1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSVIDEO1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mszh_decoder` (libavcodec/lcldec.c).
pub const FF_MSZH_DECODER: AVCodec = AVCodec {
    name: "mszh",
    long_name: "LCL (LossLess Codec Library) MSZH",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MSZH,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_mv30_decoder` (libavcodec/mv30.c).
pub const FF_MV30_DECODER: AVCodec = AVCodec {
    name: "mv30",
    long_name: "MidiVid 3.0",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MV30,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mvc1_decoder` (libavcodec/mvcdec.c).
pub const FF_MVC1_DECODER: AVCodec = AVCodec {
    name: "mvc1",
    long_name: "Silicon Graphics Motion Video Compressor 1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MVC1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mvc2_decoder` (libavcodec/mvcdec.c).
pub const FF_MVC2_DECODER: AVCodec = AVCodec {
    name: "mvc2",
    long_name: "Silicon Graphics Motion Video Compressor 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MVC2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_mxpeg_decoder` (libavcodec/mxpegdec.c).
pub const FF_MXPEG_DECODER: AVCodec = AVCodec {
    name: "mxpeg",
    long_name: "Mobotix MxPEG video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_MXPEG,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_notchlc_decoder` (libavcodec/notchlc.c).
pub const FF_NOTCHLC_DECODER: AVCodec = AVCodec {
    name: "notchlc",
    long_name: "NotchLC",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_NOTCHLC,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_nuv_decoder` (libavcodec/nuv.c).
pub const FF_NUV_DECODER: AVCodec = AVCodec {
    name: "nuv",
    long_name: "NuppelVideo/RTJPEG",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_NUV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_paf_video_decoder` (libavcodec/pafvideo.c).
pub const FF_PAF_VIDEO_DECODER: AVCodec = AVCodec {
    name: "paf_video",
    long_name: "Amazing Studio Packed Animation File Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PAF_VIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_pdv_decoder` (libavcodec/pdvdec.c).
pub const FF_PDV_DECODER: AVCodec = AVCodec {
    name: "pdv",
    long_name: "PDV (PlayDate Video)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PDV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_pgx_decoder` (libavcodec/pgxdec.c).
pub const FF_PGX_DECODER: AVCodec = AVCodec {
    name: "pgx",
    long_name: "PGX (JPEG2000 Test Format)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PGX,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_pictor_decoder` (libavcodec/pictordec.c).
pub const FF_PICTOR_DECODER: AVCodec = AVCodec {
    name: "pictor",
    long_name: "Pictor/PC Paint",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PICTOR,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_prores_decoder` (libavcodec/proresdec.c).
pub const FF_PRORES_DECODER: AVCodec = AVCodec {
    name: "prores",
    long_name: "Apple ProRes (iCodec Pro)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PRORES,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_prores_raw_decoder` (libavcodec/prores_raw.c).
pub const FF_PRORES_RAW_DECODER: AVCodec = AVCodec {
    name: "prores_raw",
    long_name: "Apple ProRes RAW",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PRORES_RAW,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_prosumer_decoder` (libavcodec/prosumer.c).
pub const FF_PROSUMER_DECODER: AVCodec = AVCodec {
    name: "prosumer",
    long_name: "Brooktree ProSumer Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PROSUMER,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_ptx_decoder` (libavcodec/ptx.c).
pub const FF_PTX_DECODER: AVCodec = AVCodec {
    name: "ptx",
    long_name: "V.Flash PTX image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_PTX,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_qoi_decoder` (libavcodec/qoidec.c).
pub const FF_QOI_DECODER: AVCodec = AVCodec {
    name: "qoi",
    long_name: "QOI (Quite OK Image format) image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_QOI,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_qpeg_decoder` (libavcodec/qpeg.c).
pub const FF_QPEG_DECODER: AVCodec = AVCodec {
    name: "qpeg",
    long_name: "Q-team QPEG",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_QPEG,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_r10k_decoder` (libavcodec/r210dec.c).
pub const FF_R10K_DECODER: AVCodec = AVCodec {
    name: "r10k",
    long_name: "AJA Kona 10-bit RGB Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_R10K,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_r210_decoder` (libavcodec/r210dec.c).
pub const FF_R210_DECODER: AVCodec = AVCodec {
    name: "r210",
    long_name: "Uncompressed RGB 10-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_R210,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_rawvideo_decoder` (libavcodec/rawdec.c).
pub const FF_RAWVIDEO_DECODER: AVCodec = AVCodec {
    name: "rawvideo",
    long_name: "raw video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RAWVIDEO,
    capabilities: AV_CODEC_CAP_PARAM_CHANGE,
    kind: AVCodecKind::Decoder,
};
/// `ff_rl2_decoder` (libavcodec/rl2.c).
pub const FF_RL2_DECODER: AVCodec = AVCodec {
    name: "rl2",
    long_name: "RL2 video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RL2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_roq_decoder` (libavcodec/roqvideodec.c).
pub const FF_ROQ_DECODER: AVCodec = AVCodec {
    name: "roqvideo",
    long_name: "id RoQ video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ROQ,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_rpza_decoder` (libavcodec/rpza.c).
pub const FF_RPZA_DECODER: AVCodec = AVCodec {
    name: "rpza",
    long_name: "QuickTime video (RPZA)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RPZA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_rtv1_decoder` (libavcodec/rtv1.c).
pub const FF_RTV1_DECODER: AVCodec = AVCodec {
    name: "rtv1",
    long_name: "RTV1 (RivaTuner Video)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RTV1,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_rv10_decoder` (libavcodec/rv10.c).
pub const FF_RV10_DECODER: AVCodec = AVCodec {
    name: "rv10",
    long_name: "RealVideo 1.0",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RV10,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_rv20_decoder` (libavcodec/rv10.c).
pub const FF_RV20_DECODER: AVCodec = AVCodec {
    name: "rv20",
    long_name: "RealVideo 2.0",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RV20,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_sanm_decoder` (libavcodec/sanm.c).
pub const FF_SANM_DECODER: AVCodec = AVCodec {
    name: "sanm",
    long_name: "LucasArts SANM/Smush video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SANM,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_screenpresso_decoder` (libavcodec/screenpresso.c).
pub const FF_SCREENPRESSO_DECODER: AVCodec = AVCodec {
    name: "screenpresso",
    long_name: "Screenpresso",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SCREENPRESSO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_sgirle_decoder` (libavcodec/sgirledec.c).
pub const FF_SGIRLE_DECODER: AVCodec = AVCodec {
    name: "sgirle",
    long_name: "Silicon Graphics RLE 8-bit video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SGIRLE,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_sheervideo_decoder` (libavcodec/sheervideo.c).
pub const FF_SHEERVIDEO_DECODER: AVCodec = AVCodec {
    name: "sheervideo",
    long_name: "BitJazz SheerVideo",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SHEERVIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_simbiosis_imx_decoder` (libavcodec/imx.c).
pub const FF_SIMBIOSIS_IMX_DECODER: AVCodec = AVCodec {
    name: "simbiosis_imx",
    long_name: "Simbiosis Interactive IMX Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SIMBIOSIS_IMX,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_smacker_decoder` (libavcodec/smacker.c).
pub const FF_SMACKER_DECODER: AVCodec = AVCodec {
    name: "smackvid",
    long_name: "Smacker video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SMACKVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_smc_decoder` (libavcodec/smc.c).
pub const FF_SMC_DECODER: AVCodec = AVCodec {
    name: "smc",
    long_name: "QuickTime Graphics (SMC)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SMC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_snow_decoder` (libavcodec/snowdec.c).
pub const FF_SNOW_DECODER: AVCodec = AVCodec {
    name: "snow",
    long_name: "Snow",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SNOW,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_sp5x_decoder` (libavcodec/sp5xdec.c).
pub const FF_SP5X_DECODER: AVCodec = AVCodec {
    name: "sp5x",
    long_name: "Sunplus JPEG (SP5X)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SP5X,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_speedhq_decoder` (libavcodec/speedhqdec.c).
pub const FF_SPEEDHQ_DECODER: AVCodec = AVCodec {
    name: "speedhq",
    long_name: "NewTek SpeedHQ",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SPEEDHQ,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_srgc_decoder` (libavcodec/mscc.c).
pub const FF_SRGC_DECODER: AVCodec = AVCodec {
    name: "srgc",
    long_name: "Screen Recorder Gold Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SRGC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_svq1_decoder` (libavcodec/svq1dec.c).
pub const FF_SVQ1_DECODER: AVCodec = AVCodec {
    name: "svq1",
    long_name: "Sorenson Vector Quantizer 1 / Sorenson Video 1 / SVQ1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SVQ1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_svq3_decoder` (libavcodec/svq3.c).
pub const FF_SVQ3_DECODER: AVCodec = AVCodec {
    name: "svq3",
    long_name: "Sorenson Vector Quantizer 3 / Sorenson Video 3 / SVQ3",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_SVQ3,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_targa_decoder` (libavcodec/targa.c).
pub const FF_TARGA_DECODER: AVCodec = AVCodec {
    name: "targa",
    long_name: "Truevision Targa image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TARGA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_targa_y216_decoder` (libavcodec/targa_y216dec.c).
pub const FF_TARGA_Y216_DECODER: AVCodec = AVCodec {
    name: "targa_y216",
    long_name: "Pinnacle TARGA CineWave YUV16",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TARGA_Y216,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_tdsc_decoder` (libavcodec/tdsc.c).
pub const FF_TDSC_DECODER: AVCodec = AVCodec {
    name: "tdsc",
    long_name: "TDSC",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TDSC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_theora_decoder` (libavcodec/vp3.c).
pub const FF_THEORA_DECODER: AVCodec = AVCodec {
    name: "theora",
    long_name: "Theora",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_THEORA,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_tiertexseqvideo_decoder` (libavcodec/tiertexseqv.c).
pub const FF_TIERTEXSEQVIDEO_DECODER: AVCodec = AVCodec {
    name: "tiertexseqvideo",
    long_name: "Tiertex Limited SEQ video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TIERTEXSEQVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_tmv_decoder` (libavcodec/tmv.c).
pub const FF_TMV_DECODER: AVCodec = AVCodec {
    name: "tmv",
    long_name: "8088flex TMV",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TMV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_truemotion1_decoder` (libavcodec/truemotion1.c).
pub const FF_TRUEMOTION1_DECODER: AVCodec = AVCodec {
    name: "truemotion1",
    long_name: "Duck TrueMotion 1.0",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TRUEMOTION1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_truemotion2_decoder` (libavcodec/truemotion2.c).
pub const FF_TRUEMOTION2_DECODER: AVCodec = AVCodec {
    name: "truemotion2",
    long_name: "Duck TrueMotion 2.0",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TRUEMOTION2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_truemotion2rt_decoder` (libavcodec/truemotion2rt.c).
pub const FF_TRUEMOTION2RT_DECODER: AVCodec = AVCodec {
    name: "truemotion2rt",
    long_name: "Duck TrueMotion 2.0 Real Time",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TRUEMOTION2RT,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_tscc_decoder` (libavcodec/tscc.c).
pub const FF_TSCC_DECODER: AVCodec = AVCodec {
    name: "camtasia",
    long_name: "TechSmith Screen Capture Codec",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TSCC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_tscc2_decoder` (libavcodec/tscc2.c).
pub const FF_TSCC2_DECODER: AVCodec = AVCodec {
    name: "tscc2",
    long_name: "TechSmith Screen Codec 2",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_TSCC2,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_ulti_decoder` (libavcodec/ulti.c).
pub const FF_ULTI_DECODER: AVCodec = AVCodec {
    name: "ultimotion",
    long_name: "IBM UltiMotion",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ULTI,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_utvideo_decoder` (libavcodec/utvideodec.c).
pub const FF_UTVIDEO_DECODER: AVCodec = AVCodec {
    name: "utvideo",
    long_name: "Ut Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_UTVIDEO,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_v210_decoder` (libavcodec/v210dec.c).
pub const FF_V210_DECODER: AVCodec = AVCodec {
    name: "v210",
    long_name: "Uncompressed 4:2:2 10-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_V210,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_v210x_decoder` (libavcodec/v210x.c).
pub const FF_V210X_DECODER: AVCodec = AVCodec {
    name: "v210x",
    long_name: "Uncompressed 4:2:2 10-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_V210X,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vb_decoder` (libavcodec/vb.c).
pub const FF_VB_DECODER: AVCodec = AVCodec {
    name: "vb",
    long_name: "Beam Software VB",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VB,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vc1_decoder` (libavcodec/vc1dec.c).
pub const FF_VC1_DECODER: AVCodec = AVCodec {
    name: "vc1",
    long_name: "SMPTE VC-1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VC1,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_vcr1_decoder` (libavcodec/vcr1.c).
pub const FF_VCR1_DECODER: AVCodec = AVCodec {
    name: "vcr1",
    long_name: "ATI VCR1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VCR1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vmdvideo_decoder` (libavcodec/vmdvideo.c).
pub const FF_VMDVIDEO_DECODER: AVCodec = AVCodec {
    name: "vmdvideo",
    long_name: "Sierra VMD video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VMDVIDEO,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vmix_decoder` (libavcodec/vmixdec.c).
pub const FF_VMIX_DECODER: AVCodec = AVCodec {
    name: "vmix",
    long_name: "vMix Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VMIX,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_vmnc_decoder` (libavcodec/vmnc.c).
pub const FF_VMNC_DECODER: AVCodec = AVCodec {
    name: "vmnc",
    long_name: "VMware Screen Codec / VMware Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VMNC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp3_decoder` (libavcodec/vp3.c).
pub const FF_VP3_DECODER: AVCodec = AVCodec {
    name: "vp3",
    long_name: "On2 VP3",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP3,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp4_decoder` (libavcodec/vp3.c).
pub const FF_VP4_DECODER: AVCodec = AVCodec {
    name: "vp4",
    long_name: "On2 VP4",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP4,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp5_decoder` (libavcodec/vp5.c).
pub const FF_VP5_DECODER: AVCodec = AVCodec {
    name: "vp5",
    long_name: "On2 VP5",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP5,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp6_decoder` (libavcodec/vp6.c).
pub const FF_VP6_DECODER: AVCodec = AVCodec {
    name: "vp6",
    long_name: "On2 VP6",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP6,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp6f_decoder` (libavcodec/vp6.c).
pub const FF_VP6F_DECODER: AVCodec = AVCodec {
    name: "vp6f",
    long_name: "On2 VP6 (Flash version)",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP6F,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp8_decoder` (libavcodec/vp8.c).
pub const FF_VP8_DECODER: AVCodec = AVCodec {
    name: "vp8",
    long_name: "On2 VP8",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP8,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_vp9_decoder` (libavcodec/vp9.c).
pub const FF_VP9_DECODER: AVCodec = AVCodec {
    name: "vp9",
    long_name: "Google VP9",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VP9,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS | AV_CODEC_CAP_SLICE_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_vqa_decoder` (libavcodec/vqavideo.c).
pub const FF_VQA_DECODER: AVCodec = AVCodec {
    name: "vqavideo",
    long_name: "Westwood Studios VQA (Vector Quantized Animation) video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WS_VQA,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_wrapped_avframe_decoder` (libavcodec/wrapped_avframe.c).
pub const FF_WRAPPED_AVFRAME_DECODER: AVCodec = AVCodec {
    name: "wrapped_avframe",
    long_name: "AVPacket to AVFrame passthrough",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WRAPPED_AVFRAME,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_wmv1_decoder` (libavcodec/msmpeg4dec.c).
pub const FF_WMV1_DECODER: AVCodec = AVCodec {
    name: "wmv1",
    long_name: "Windows Media Video 7",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WMV1,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_wmv2_decoder` (libavcodec/wmv2dec.c).
pub const FF_WMV2_DECODER: AVCodec = AVCodec {
    name: "wmv2",
    long_name: "Windows Media Video 8",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WMV2,
    capabilities: AV_CODEC_CAP_DRAW_HORIZ_BAND | AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_wmv3_decoder` (libavcodec/vc1dec.c).
pub const FF_WMV3_DECODER: AVCodec = AVCodec {
    name: "wmv3",
    long_name: "Windows Media Video 9",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WMV3,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_wnv1_decoder` (libavcodec/wnv1.c).
pub const FF_WNV1_DECODER: AVCodec = AVCodec {
    name: "wnv1",
    long_name: "Winnov WNV1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WNV1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_xan_wc3_decoder` (libavcodec/xan.c).
pub const FF_XAN_WC3_DECODER: AVCodec = AVCodec {
    name: "xan_wc3",
    long_name: "Wing Commander III / Xan",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_XAN_WC3,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_xan_wc4_decoder` (libavcodec/xxan.c).
pub const FF_XAN_WC4_DECODER: AVCodec = AVCodec {
    name: "xan_wc4",
    long_name: "Wing Commander IV / Xxan",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_XAN_WC4,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_xpm_decoder` (libavcodec/xpmdec.c).
pub const FF_XPM_DECODER: AVCodec = AVCodec {
    name: "xpm",
    long_name: "XPM (X PixMap) image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_XPM,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_y41p_decoder` (libavcodec/y41pdec.c).
pub const FF_Y41P_DECODER: AVCodec = AVCodec {
    name: "y41p",
    long_name: "Uncompressed YUV 4:1:1 12-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_Y41P,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_yop_decoder` (libavcodec/yop.c).
pub const FF_YOP_DECODER: AVCodec = AVCodec {
    name: "yop",
    long_name: "Psygnosis YOP Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_YOP,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_yuv4_decoder` (libavcodec/yuv4dec.c).
pub const FF_YUV4_DECODER: AVCodec = AVCodec {
    name: "yuv4",
    long_name: "Uncompressed packed 4:2:0",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_YUV4,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_zero12v_decoder` (libavcodec/012v.c).
pub const FF_ZERO12V_DECODER: AVCodec = AVCodec {
    name: "012v",
    long_name: "Uncompressed 4:2:2 10-bit",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_012V,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_zerocodec_decoder` (libavcodec/zerocodec.c).
pub const FF_ZEROCODEC_DECODER: AVCodec = AVCodec {
    name: "zerocodec",
    long_name: "ZeroCodec Lossless Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ZEROCODEC,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_zlib_decoder` (libavcodec/lcldec.c).
pub const FF_ZLIB_DECODER: AVCodec = AVCodec {
    name: "zlib",
    long_name: "LCL (LossLess Codec Library) ZLIB",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ZLIB,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_zmbv_decoder` (libavcodec/zmbv.c).
pub const FF_ZMBV_DECODER: AVCodec = AVCodec {
    name: "zmbv",
    long_name: "Zip Motion Blocks Video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_ZMBV,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_hdr_decoder` (libavcodec/hdrdec.c).
pub const FF_HDR_DECODER: AVCodec = AVCodec {
    name: "hdr",
    long_name: "HDR (Radiance RGBE format) image",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_RADIANCE_HDR,
    capabilities: AV_CODEC_CAP_DR1 | AV_CODEC_CAP_FRAME_THREADS,
    kind: AVCodecKind::Decoder,
};
/// `ff_ass_decoder` (libavcodec/assdec.c).
pub const FF_ASS_DECODER: AVCodec = AVCodec {
    name: "ass",
    long_name: "ASS (Advanced SubStation Alpha) subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_ASS,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_ccaption_decoder` (libavcodec/ccaption_dec.c).
pub const FF_CCAPTION_DECODER: AVCodec = AVCodec {
    name: "cc_dec",
    long_name: "Closed Captions (EIA-608 / CEA-708)",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_EIA_608,
    capabilities: AV_CODEC_CAP_DELAY,
    kind: AVCodecKind::Decoder,
};
/// `ff_dvbsub_decoder` (libavcodec/dvbsubdec.c).
pub const FF_DVBSUB_DECODER: AVCodec = AVCodec {
    name: "dvbsub",
    long_name: "DVB subtitles",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_DVB_SUBTITLE,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_dvdsub_decoder` (libavcodec/dvdsubdec.c).
pub const FF_DVDSUB_DECODER: AVCodec = AVCodec {
    name: "dvdsub",
    long_name: "DVD subtitles",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_DVD_SUBTITLE,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_jacosub_decoder` (libavcodec/jacosubdec.c).
pub const FF_JACOSUB_DECODER: AVCodec = AVCodec {
    name: "jacosub",
    long_name: "JACOsub subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_JACOSUB,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_microdvd_decoder` (libavcodec/microdvddec.c).
pub const FF_MICRODVD_DECODER: AVCodec = AVCodec {
    name: "microdvd",
    long_name: "MicroDVD subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_MICRODVD,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_movtext_decoder` (libavcodec/movtextdec.c).
pub const FF_MOVTEXT_DECODER: AVCodec = AVCodec {
    name: "mov_text",
    long_name: "3GPP Timed Text subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_MOV_TEXT,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_mpl2_decoder` (libavcodec/mpl2dec.c).
pub const FF_MPL2_DECODER: AVCodec = AVCodec {
    name: "mpl2",
    long_name: "MPL2 subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_MPL2,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_pgssub_decoder` (libavcodec/pgssubdec.c).
pub const FF_PGSSUB_DECODER: AVCodec = AVCodec {
    name: "pgssub",
    long_name: "HDMV Presentation Graphic Stream subtitles",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_HDMV_PGS_SUBTITLE,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_pjs_decoder` (libavcodec/textdec.c).
pub const FF_PJS_DECODER: AVCodec = AVCodec {
    name: "pjs",
    long_name: "PJS subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_PJS,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_realtext_decoder` (libavcodec/realtextdec.c).
pub const FF_REALTEXT_DECODER: AVCodec = AVCodec {
    name: "realtext",
    long_name: "RealText subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_REALTEXT,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_sami_decoder` (libavcodec/samidec.c).
pub const FF_SAMI_DECODER: AVCodec = AVCodec {
    name: "sami",
    long_name: "SAMI subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_SAMI,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_srt_decoder` (libavcodec/srtdec.c).
pub const FF_SRT_DECODER: AVCodec = AVCodec {
    name: "srt",
    long_name: "SubRip subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_SUBRIP,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_stl_decoder` (libavcodec/textdec.c).
pub const FF_STL_DECODER: AVCodec = AVCodec {
    name: "stl",
    long_name: "Spruce subtitle format",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_STL,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_subviewer_decoder` (libavcodec/subviewerdec.c).
pub const FF_SUBVIEWER_DECODER: AVCodec = AVCodec {
    name: "subviewer",
    long_name: "SubViewer subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_SUBVIEWER,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_subviewer1_decoder` (libavcodec/textdec.c).
pub const FF_SUBVIEWER1_DECODER: AVCodec = AVCodec {
    name: "subviewer1",
    long_name: "SubViewer1 subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_SUBVIEWER1,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_text_decoder` (libavcodec/textdec.c).
pub const FF_TEXT_DECODER: AVCodec = AVCodec {
    name: "text",
    long_name: "Raw text subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_TEXT,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_vplayer_decoder` (libavcodec/textdec.c).
pub const FF_VPLAYER_DECODER: AVCodec = AVCodec {
    name: "vplayer",
    long_name: "VPlayer subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_VPLAYER,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_webvtt_decoder` (libavcodec/webvttdec.c).
pub const FF_WEBVTT_DECODER: AVCodec = AVCodec {
    name: "webvtt",
    long_name: "WebVTT subtitle",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_WEBVTT,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_xsub_decoder` (libavcodec/xsubdec.c).
pub const FF_XSUB_DECODER: AVCodec = AVCodec {
    name: "xsub",
    long_name: "XSUB",
    media_type: AVMEDIA_TYPE_SUBTITLE,
    id: AV_CODEC_ID_XSUB,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};
/// `ff_bintext_decoder` (libavcodec/bintext.c).
pub const FF_BINTEXT_DECODER: AVCodec = AVCodec {
    name: "bintext",
    long_name: "Binary text",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_BINTEXT,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_xbin_decoder` (libavcodec/bintext.c).
pub const FF_XBIN_DECODER: AVCodec = AVCodec {
    name: "xbin",
    long_name: "eXtended BINary text",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_XBIN,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_idf_decoder` (libavcodec/bintext.c).
pub const FF_IDF_DECODER: AVCodec = AVCodec {
    name: "idf",
    long_name: "iCEDraw text",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_IDF,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_av1_decoder` (libavcodec/av1dec.c).
pub const FF_AV1_DECODER: AVCodec = AVCodec {
    name: "av1",
    long_name: "Alliance for Open Media AV1",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_AV1,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};
/// `ff_vnull_decoder` (libavcodec/null.c).
pub const FF_VNULL_DECODER: AVCodec = AVCodec {
    name: "vnull",
    long_name: "null video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VNULL,
    capabilities: AV_CODEC_CAP_DR1,
    kind: AVCodecKind::Decoder,
};

// ===========================================================================
// libavcodec/codec_list.c (generated by configure)
//
// C: `static const FFCodec * const codec_list[] = { &ff_..., NULL };`.
// The NULL terminator is implicit in the Rust slice. Only the codecs
// enabled in this crate are present (a configure that enables exactly
// the ported components); the relative order is upstream's.
// ===========================================================================
pub static CODEC_LIST: &[&AVCodec] = &[
    &FF_A64MULTI_ENCODER,
    &FF_A64MULTI5_ENCODER,
    &FF_AVRP_ENCODER,
    &FF_AVUI_ENCODER,
    &FF_BITPACKED_ENCODER,
    &FF_CFHD_ENCODER,
    &FF_CINEPAK_ENCODER,
    &FF_CLJR_ENCODER,
    &FF_DVVIDEO_ENCODER,
    &FF_FFVHUFF_ENCODER,
    &FF_H261_ENCODER,
    &FF_HUFFYUV_ENCODER,
    &FF_MJPEG_ENCODER,
    &FF_MPEG1VIDEO_ENCODER,
    &FF_MPEG2VIDEO_ENCODER,
    &FF_MSRLE_ENCODER,
    &FF_MSVIDEO1_ENCODER,
    &FF_PDV_ENCODER,
    &FF_PRORES_KS_ENCODER,
    &FF_R10K_ENCODER,
    &FF_R210_ENCODER,
    &FF_RAWVIDEO_ENCODER,
    &FF_ROQ_ENCODER,
    &FF_RPZA_ENCODER,
    &FF_SMC_ENCODER,
    &FF_SPEEDHQ_ENCODER,
    &FF_SVQ1_ENCODER,
    &FF_TARGA_ENCODER,
    &FF_UTVIDEO_ENCODER,
    &FF_V210_ENCODER,
    &FF_WRAPPED_AVFRAME_ENCODER,
    &FF_Y41P_ENCODER,
    &FF_ZMBV_ENCODER,
    &FF_VNULL_ENCODER,
    &FF_AASC_DECODER,
    &FF_AIC_DECODER,
    &FF_ALIAS_PIX_DECODER,
    &FF_AGM_DECODER,
    &FF_AMV_DECODER,
    &FF_ANM_DECODER,
    &FF_ANSI_DECODER,
    &FF_APV_DECODER,
    &FF_ARBC_DECODER,
    &FF_ARGO_DECODER,
    &FF_ASV1_DECODER,
    &FF_ASV2_DECODER,
    &FF_AURA_DECODER,
    &FF_AURA2_DECODER,
    &FF_AVRP_DECODER,
    &FF_AVRN_DECODER,
    &FF_AVS_DECODER,
    &FF_AVUI_DECODER,
    &FF_BETHSOFTVID_DECODER,
    &FF_BFI_DECODER,
    &FF_BINK_DECODER,
    &FF_BITPACKED_DECODER,
    &FF_BMV_VIDEO_DECODER,
    &FF_C93_DECODER,
    &FF_CAVS_DECODER,
    &FF_CDGRAPHICS_DECODER,
    &FF_CDTOONS_DECODER,
    &FF_CDXL_DECODER,
    &FF_CFHD_DECODER,
    &FF_CINEPAK_DECODER,
    &FF_CLEARVIDEO_DECODER,
    &FF_CLJR_DECODER,
    &FF_CLLC_DECODER,
    &FF_CSCD_DECODER,
    &FF_DDS_DECODER,
    &FF_DFA_DECODER,
    &FF_DIRAC_DECODER,
    &FF_DNXHD_DECODER,
    &FF_DSICINVIDEO_DECODER,
    &FF_DVVIDEO_DECODER,
    &FF_DXA_DECODER,
    &FF_DXV_DECODER,
    &FF_EACMV_DECODER,
    &FF_EAMAD_DECODER,
    &FF_EATGQ_DECODER,
    &FF_EATGV_DECODER,
    &FF_EATQI_DECODER,
    &FF_EIGHTBPS_DECODER,
    &FF_ESCAPE124_DECODER,
    &FF_ESCAPE130_DECODER,
    &FF_FFV1_DECODER,
    &FF_FFVHUFF_DECODER,
    &FF_FITS_DECODER,
    &FF_FLASHSV_DECODER,
    &FF_FLASHSV2_DECODER,
    &FF_FLIC_DECODER,
    &FF_FLV_DECODER,
    &FF_FMVC_DECODER,
    &FF_FOURXM_DECODER,
    &FF_FRAPS_DECODER,
    &FF_FRWU_DECODER,
    &FF_G2M_DECODER,
    &FF_GDV_DECODER,
    &FF_GEM_DECODER,
    &FF_H261_DECODER,
    &FF_H263I_DECODER,
    &FF_H263P_DECODER,
    &FF_H264_DECODER,
    &FF_HAP_DECODER,
    &FF_HEVC_DECODER,
    &FF_HNM4_VIDEO_DECODER,
    &FF_HQ_HQA_DECODER,
    &FF_HQX_DECODER,
    &FF_HUFFYUV_DECODER,
    &FF_HYMT_DECODER,
    &FF_IDCIN_DECODER,
    &FF_IMM6_DECODER,
    &FF_INDEO2_DECODER,
    &FF_INDEO3_DECODER,
    &FF_INDEO4_DECODER,
    &FF_INDEO5_DECODER,
    &FF_INTERPLAY_VIDEO_DECODER,
    &FF_JPEGLS_DECODER,
    &FF_JV_DECODER,
    &FF_KGV1_DECODER,
    &FF_KMVC_DECODER,
    &FF_LAGARITH_DECODER,
    &FF_LEAD_DECODER,
    &FF_LOCO_DECODER,
    &FF_LSCR_DECODER,
    &FF_M101_DECODER,
    &FF_MAGICYUV_DECODER,
    &FF_MDEC_DECODER,
    &FF_MIMIC_DECODER,
    &FF_MJPEG_DECODER,
    &FF_MJPEGB_DECODER,
    &FF_MMVIDEO_DECODER,
    &FF_MOBICLIP_DECODER,
    &FF_MOTIONPIXELS_DECODER,
    &FF_MPEG1VIDEO_DECODER,
    &FF_MPEG2VIDEO_DECODER,
    &FF_MPEG4_DECODER,
    &FF_MSA1_DECODER,
    &FF_MSCC_DECODER,
    &FF_MSMPEG4V1_DECODER,
    &FF_MSMPEG4V2_DECODER,
    &FF_MSMPEG4V3_DECODER,
    &FF_MSP2_DECODER,
    &FF_MSRLE_DECODER,
    &FF_MSS1_DECODER,
    &FF_MSS2_DECODER,
    &FF_MSVIDEO1_DECODER,
    &FF_MSZH_DECODER,
    &FF_MV30_DECODER,
    &FF_MVC1_DECODER,
    &FF_MVC2_DECODER,
    &FF_MXPEG_DECODER,
    &FF_NOTCHLC_DECODER,
    &FF_NUV_DECODER,
    &FF_PAF_VIDEO_DECODER,
    &FF_PDV_DECODER,
    &FF_PGX_DECODER,
    &FF_PICTOR_DECODER,
    &FF_PRORES_DECODER,
    &FF_PRORES_RAW_DECODER,
    &FF_PROSUMER_DECODER,
    &FF_PTX_DECODER,
    &FF_QOI_DECODER,
    &FF_QPEG_DECODER,
    &FF_R10K_DECODER,
    &FF_R210_DECODER,
    &FF_RAWVIDEO_DECODER,
    &FF_RL2_DECODER,
    &FF_ROQ_DECODER,
    &FF_RPZA_DECODER,
    &FF_RTV1_DECODER,
    &FF_RV10_DECODER,
    &FF_RV20_DECODER,
    &FF_SANM_DECODER,
    &FF_SCREENPRESSO_DECODER,
    &FF_SGIRLE_DECODER,
    &FF_SHEERVIDEO_DECODER,
    &FF_SIMBIOSIS_IMX_DECODER,
    &FF_SMACKER_DECODER,
    &FF_SMC_DECODER,
    &FF_SNOW_DECODER,
    &FF_SP5X_DECODER,
    &FF_SPEEDHQ_DECODER,
    &FF_SRGC_DECODER,
    &FF_SVQ1_DECODER,
    &FF_SVQ3_DECODER,
    &FF_TARGA_DECODER,
    &FF_TARGA_Y216_DECODER,
    &FF_TDSC_DECODER,
    &FF_THEORA_DECODER,
    &FF_TIERTEXSEQVIDEO_DECODER,
    &FF_TMV_DECODER,
    &FF_TRUEMOTION1_DECODER,
    &FF_TRUEMOTION2_DECODER,
    &FF_TRUEMOTION2RT_DECODER,
    &FF_TSCC_DECODER,
    &FF_TSCC2_DECODER,
    &FF_ULTI_DECODER,
    &FF_UTVIDEO_DECODER,
    &FF_V210_DECODER,
    &FF_V210X_DECODER,
    &FF_VB_DECODER,
    &FF_VC1_DECODER,
    &FF_VCR1_DECODER,
    &FF_VMDVIDEO_DECODER,
    &FF_VMIX_DECODER,
    &FF_VMNC_DECODER,
    &FF_VP3_DECODER,
    &FF_VP4_DECODER,
    &FF_VP5_DECODER,
    &FF_VP6_DECODER,
    &FF_VP6F_DECODER,
    &FF_VP8_DECODER,
    &FF_VP9_DECODER,
    &FF_VQA_DECODER,
    &FF_WRAPPED_AVFRAME_DECODER,
    &FF_WMV1_DECODER,
    &FF_WMV2_DECODER,
    &FF_WMV3_DECODER,
    &FF_WNV1_DECODER,
    &FF_XAN_WC3_DECODER,
    &FF_XAN_WC4_DECODER,
    &FF_XPM_DECODER,
    &FF_Y41P_DECODER,
    &FF_YOP_DECODER,
    &FF_YUV4_DECODER,
    &FF_ZERO12V_DECODER,
    &FF_ZEROCODEC_DECODER,
    &FF_ZLIB_DECODER,
    &FF_ZMBV_DECODER,
    &FF_HDR_DECODER,
    &FF_ASS_DECODER,
    &FF_CCAPTION_DECODER,
    &FF_DVBSUB_DECODER,
    &FF_DVDSUB_DECODER,
    &FF_JACOSUB_DECODER,
    &FF_MICRODVD_DECODER,
    &FF_MOVTEXT_DECODER,
    &FF_MPL2_DECODER,
    &FF_PGSSUB_DECODER,
    &FF_PJS_DECODER,
    &FF_REALTEXT_DECODER,
    &FF_SAMI_DECODER,
    &FF_SRT_DECODER,
    &FF_STL_DECODER,
    &FF_SUBVIEWER_DECODER,
    &FF_SUBVIEWER1_DECODER,
    &FF_TEXT_DECODER,
    &FF_VPLAYER_DECODER,
    &FF_WEBVTT_DECODER,
    &FF_XSUB_DECODER,
    &FF_BINTEXT_DECODER,
    &FF_XBIN_DECODER,
    &FF_IDF_DECODER,
    &FF_AV1_DECODER,
    &FF_VNULL_DECODER,
];

// ===========================================================================
// Registration layer (Rust-idiomatic)
//
// C has no runtime registry: codec_list[] IS the registration, and
// avcodec_alloc_context3(codec) + avcodec_open2() instantiate from the
// static FFCodec callbacks. In this crate the live objects are the
// Decoder/Encoder trait objects, so the factories below wire each
// descriptor to its Rust struct for use with
// rustmpeg_codec_core::traits::CodecRegistry (and the core crate's
// avcodec_find_decoder/encoder, which build an AVCodecHandle).
//
// Documented limit: a few parameterized decoders (Vc1Decoder,
// Mpeg12Decoder, ...) take their AVCodecID from AVCodecParameters at
// open() rather than from the constructor, so before open() their
// trait-object name()/codec_id() may not match the descriptor. The
// descriptors returned by the find functions above are always the
// upstream-correct static ones.
// ===========================================================================
type DecoderFactory = fn() -> Box<dyn Decoder + Send>;
type EncoderFactory = fn() -> Box<dyn Encoder + Send>;

static DECODER_FACTORIES: &[(&AVCodec, DecoderFactory)] = &[
    (&FF_AASC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::aasc::AascDecoder::new()) }),
    (&FF_AIC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::aic::AicDecoder::new()) }),
    (&FF_ALIAS_PIX_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::aliaspix::AliasPixDecoder::new()) }),
    (&FF_AGM_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::agm::AgmDecoder::new()) }),
    (&FF_AMV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::sp5x::Sp5xDecoder::new()) }),
    (&FF_ANM_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::anm::AnmDecoder::new()) }),
    (&FF_ANSI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::ansi::AnsiDecoder::new()) }),
    (&FF_APV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::apv::ApvDecoder::new()) }),
    (&FF_ARBC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::arbc::ArbcDecoder::new()) }),
    (&FF_ARGO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::argo::ArgoDecoder::new()) }),
    (&FF_ASV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::asv::AsvDecoder::new(AV_CODEC_ID_ASV1)) }),
    (&FF_ASV2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::asv::AsvDecoder::new(AV_CODEC_ID_ASV2)) }),
    (&FF_AURA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cyuv::CyuvDecoder::new_aura()) }),
    (&FF_AURA2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::aura2::Aura2Decoder::new()) }),
    (&FF_AVRP_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::r210::R210Decoder::new(AV_CODEC_ID_AVRP)) }),
    (&FF_AVRN_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::avrn::AvrnDecoder::new()) }),
    (&FF_AVS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::avs::AvsDecoder::new()) }),
    (&FF_AVUI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::avui::AvuiDecoder::new()) }),
    (&FF_BETHSOFTVID_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bethsoft::BethsoftDecoder::new()) }),
    (&FF_BFI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bfi::BfiDecoder::new()) }),
    (&FF_BINK_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bink::BinkDecoder::new()) }),
    (&FF_BITPACKED_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bitpacked::BitpackedDecoder::new()) }),
    (&FF_BMV_VIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bmvvideo::BmvDecoder::new()) }),
    (&FF_C93_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::c93::C93Decoder::new()) }),
    (&FF_CAVS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cavs::CavsDecoder::new()) }),
    (&FF_CDGRAPHICS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cdg::CdgDecoder::new()) }),
    (&FF_CDTOONS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cdtoons::CdToonsDecoder::new()) }),
    (&FF_CDXL_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cdxl::CdxlDecoder::new()) }),
    (&FF_CFHD_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cfhd::CfhdDecoder::new()) }),
    (&FF_CINEPAK_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cinepak::CinepakDecoder::new()) }),
    (&FF_CLEARVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::clearvideo::ClearVideoDecoder::new()) }),
    (&FF_CLJR_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cljr::CljrDecoder::new()) }),
    (&FF_CLLC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cllc::CllcDecoder::new()) }),
    (&FF_CSCD_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::cscd::CscdDecoder::new()) }),
    (&FF_DDS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dds::DdsDecoder::new()) }),
    (&FF_DFA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dfa::DfaDecoder::new()) }),
    (&FF_DIRAC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dirac::DiracDecoder::new()) }),
    (&FF_DNXHD_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dnxhd::DnxhdDecoder::new()) }),
    (&FF_DSICINVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dsicinvideo::DsicinVideoDecoder::new()) }),
    (&FF_DVVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dv::DvDecoder::new()) }),
    (&FF_DXA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dxa::DxaDecoder::new()) }),
    (&FF_DXV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dxv::DxvDecoder::new()) }),
    (&FF_EACMV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::eacmv::CmvDecoder::new()) }),
    (&FF_EAMAD_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::eamad::EamadDecoder::new()) }),
    (&FF_EATGQ_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::eatgq::TgqDecoder::new()) }),
    (&FF_EATGV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::eatgv::TgvDecoder::new()) }),
    (&FF_EATQI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::eatqi::EatqiDecoder::new()) }),
    (&FF_EIGHTBPS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::eightbps::EightBpsDecoder::new()) }),
    (&FF_ESCAPE124_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::escape124::Escape124Decoder::new()) }),
    (&FF_ESCAPE130_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::escape130::Escape130Decoder::new()) }),
    (&FF_FFV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::ffv1dec::Ffv1Decoder::new()) }),
    (&FF_FFVHUFF_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::huffyuv::HuffyuvDecoder::new(AV_CODEC_ID_FFVHUFF)) }),
    (&FF_FITS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::fits::FitsDecoder::new()) }),
    (&FF_FLASHSV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::flashsv::FlashSvDecoder::new()) }),
    (&FF_FLASHSV2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::flashsv::FlashSvDecoder::new_v2()) }),
    (&FF_FLIC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::flic::FlicDecoder::new()) }),
    (&FF_FLV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::flv::FlvDecoder::new()) }),
    (&FF_FMVC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::fmvc::FmvcDecoder::new()) }),
    (&FF_FOURXM_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::fourxm::FourXDecoder::new()) }),
    (&FF_FRAPS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::fraps::FrapsDecoder::new()) }),
    (&FF_FRWU_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::frwu::FrwuDecoder::new()) }),
    (&FF_G2M_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::g2meet::G2mDecoder::new()) }),
    (&FF_GDV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::gdv::GdvDecoder::new()) }),
    (&FF_GEM_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::gem::GemDecoder::new()) }),
    (&FF_H261_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::h261::H261Decoder::new()) }),
    (&FF_H263I_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::intelh263dec::H263iDecoder::new()) }),
    (&FF_H263P_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::h263::H263Decoder::new()) }),
    (&FF_H264_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::h264::H264Decoder::new()) }),
    (&FF_HAP_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::hap::HapDecoder::new()) }),
    (&FF_HEVC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::hevc::HevcDecoder::new()) }),
    (&FF_HNM4_VIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::hnm4::Hnm4Decoder::new()) }),
    (&FF_HQ_HQA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::hq_hqa::HqHqaDecoder::new()) }),
    (&FF_HQX_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::hqx::HqxDecoder::new()) }),
    (&FF_HUFFYUV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::huffyuv::HuffyuvDecoder::new(AV_CODEC_ID_HUFFYUV)) }),
    (&FF_HYMT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::huffyuv::HuffyuvDecoder::new(AV_CODEC_ID_HYMT)) }),
    (&FF_IDCIN_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::idcin::IdcinDecoder::new()) }),
    (&FF_IMM6_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::imm6::Imm6Decoder::new()) }),
    (&FF_INDEO2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::indeo2::Indeo2Decoder::new()) }),
    (&FF_INDEO3_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::indeo3::Indeo3Decoder::new()) }),
    (&FF_INDEO4_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::indeo4::Indeo4Decoder::new()) }),
    (&FF_INDEO5_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::indeo5::Indeo5Decoder::new()) }),
    (&FF_INTERPLAY_VIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::interplay::InterplayDecoder::new()) }),
    (&FF_JPEGLS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::jpegls::JpegLsDecoder::new()) }),
    (&FF_JV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::jv::JvDecoder::new()) }),
    (&FF_KGV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::kgv1::Kgv1Decoder::new()) }),
    (&FF_KMVC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::kmvc::KmvcDecoder::new()) }),
    (&FF_LAGARITH_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::lagarith::LagarithDecoder::new()) }),
    (&FF_LEAD_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::lead::LeadDecoder::new()) }),
    (&FF_LOCO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::loco::LocoDecoder::new()) }),
    (&FF_LSCR_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::lscr::LscrDecoder::new()) }),
    (&FF_M101_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::m101::M101Decoder::new()) }),
    (&FF_MAGICYUV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::magicyuv::MagicyuvDecoder::new()) }),
    (&FF_MDEC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mdec::MdecDecoder::new()) }),
    (&FF_MIMIC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mimic::MimicDecoder::new()) }),
    (&FF_MJPEG_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mjpeg::MjpegDecoder::new()) }),
    (&FF_MJPEGB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mjpegb::MjpegBDecoder::new()) }),
    (&FF_MMVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mmvideo::MmVideoDecoder::new()) }),
    (&FF_MOBICLIP_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mobiclip::MobiclipDecoder::new()) }),
    (&FF_MOTIONPIXELS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::motionpixels::MotionPixelsDecoder::new()) }),
    (&FF_MPEG1VIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mpeg12::Mpeg12Decoder::new()) }),
    (&FF_MPEG2VIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mpeg12::Mpeg12Decoder::new()) }),
    (&FF_MPEG4_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mpeg4::Mpeg4Decoder::new()) }),
    (&FF_MSA1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mss3::Mss3Decoder::new()) }),
    (&FF_MSCC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mscc::MsccDecoder::new()) }),
    (&FF_MSMPEG4V1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msmpeg4::Msmpeg4Decoder::new(AV_CODEC_ID_MSMPEG4V1)) }),
    (&FF_MSMPEG4V2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msmpeg4::Msmpeg4Decoder::new(AV_CODEC_ID_MSMPEG4V2)) }),
    (&FF_MSMPEG4V3_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msmpeg4::Msmpeg4Decoder::new(AV_CODEC_ID_MSMPEG4V3)) }),
    (&FF_MSP2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msp2::Msp2Decoder::new()) }),
    (&FF_MSRLE_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msrle::MsrleDecoder::new()) }),
    (&FF_MSS1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mss1::Mss1Decoder::new()) }),
    (&FF_MSS2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mss2::Mss2Decoder::new()) }),
    (&FF_MSVIDEO1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msvideo1::Msvideo1Decoder::new()) }),
    (&FF_MSZH_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::lcl::LclDecoder::new(AV_CODEC_ID_MSZH)) }),
    (&FF_MV30_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mv30::Mv30Decoder::new()) }),
    (&FF_MVC1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mvcdec::MvcDecoder::new(AV_CODEC_ID_MVC1)) }),
    (&FF_MVC2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mvcdec::MvcDecoder::new(AV_CODEC_ID_MVC2)) }),
    (&FF_MXPEG_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mxpeg::MxpegDecoder::new()) }),
    (&FF_NOTCHLC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::notchlc::NotchLcDecoder::new()) }),
    (&FF_NUV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::nuv::NuvDecoder::new()) }),
    (&FF_PAF_VIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::paf::PafVideoDecoder::new()) }),
    (&FF_PDV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::pdvdec::PdvDecoder::new()) }),
    (&FF_PGX_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::pgx::PgxDecoder::new()) }),
    (&FF_PICTOR_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::pictor::PictorDecoder::new()) }),
    (&FF_PRORES_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::prores::ProresDecoder::new()) }),
    (&FF_PRORES_RAW_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::prores_raw::ProResRawDecoder::new()) }),
    (&FF_PROSUMER_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::prosumer::ProsumerDecoder::new()) }),
    (&FF_PTX_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::ptx::PtxDecoder::new()) }),
    (&FF_QOI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::qoi::QoiDecoder::new()) }),
    (&FF_QPEG_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::qpeg::QpegDecoder::new()) }),
    (&FF_R10K_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::r210::R210Decoder::new(AV_CODEC_ID_R10K)) }),
    (&FF_R210_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::r210::R210Decoder::new(AV_CODEC_ID_R210)) }),
    (&FF_RAWVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::rawvideo::RawvideoDecoder::new()) }),
    (&FF_RL2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::rl2::Rl2Decoder::new()) }),
    (&FF_ROQ_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::roq::RoqDecoder::new()) }),
    (&FF_RPZA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::rpza::RpzaDecoder::new()) }),
    (&FF_RTV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::rtv1::Rtv1Decoder::new()) }),
    (&FF_RV10_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::rv10::Rv10Decoder::new()) }),
    (&FF_RV20_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::rv10::Rv10Decoder::new_rv20()) }),
    (&FF_SANM_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::sanm::SanmDecoder::new()) }),
    (&FF_SCREENPRESSO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::screenpresso::ScreenpressoDecoder::new()) }),
    (&FF_SGIRLE_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::sgirle::SgiRleDecoder::new()) }),
    (&FF_SHEERVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::sheer::SheerVideoDecoder::new()) }),
    (&FF_SIMBIOSIS_IMX_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::imx::ImxDecoder::new()) }),
    (&FF_SMACKER_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::smacker::SmackerDecoder::new()) }),
    (&FF_SMC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::smc::SmcDecoder::new()) }),
    (&FF_SNOW_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::snow::SnowDecoder::new()) }),
    (&FF_SP5X_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::sp5x::Sp5xDecoder::new()) }),
    (&FF_SPEEDHQ_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::speedhq::SpeedHqDecoder::new()) }),
    (&FF_SRGC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::mscc::SrgcDecoder::new()) }),
    (&FF_SVQ1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::svq1::Svq1Decoder::new()) }),
    (&FF_SVQ3_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::svq3::Svq3Decoder::new()) }),
    (&FF_TARGA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::targa::TargaDecoder::new()) }),
    (&FF_TARGA_Y216_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::y216::Y216Decoder::new()) }),
    (&FF_TDSC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::tdsc::TdscDecoder::new()) }),
    (&FF_THEORA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp3::Vp3Decoder::new()) }),
    (&FF_TIERTEXSEQVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::tiertexseqv::TiertexSeqVideoDecoder::new()) }),
    (&FF_TMV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::tmv::TmvDecoder::new()) }),
    (&FF_TRUEMOTION1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::truemotion1::TrueMotion1Decoder::new()) }),
    (&FF_TRUEMOTION2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::truemotion2::TrueMotion2Decoder::new()) }),
    (&FF_TRUEMOTION2RT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::truemotion2rt::TrueMotion2RtDecoder::new()) }),
    (&FF_TSCC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::tscc::TsccDecoder::new()) }),
    (&FF_TSCC2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::tscc2::Tscc2Decoder::new()) }),
    (&FF_ULTI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::ulti::UltiDecoder::new()) }),
    (&FF_UTVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::utvideo::UtvideoDecoder::new()) }),
    (&FF_V210_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::v210::V210Decoder::new()) }),
    (&FF_V210X_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::v210x::V210xDecoder::new()) }),
    (&FF_VB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vb::VbDecoder::new()) }),
    (&FF_VC1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vc1::Vc1Decoder::new()) }),
    (&FF_VCR1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vcr1::Vcr1Decoder::new()) }),
    (&FF_VMDVIDEO_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vmd::VmdDecoder::new()) }),
    (&FF_VMIX_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vmix::VmixDecoder::new()) }),
    (&FF_VMNC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vmnc::VmncDecoder::new()) }),
    (&FF_VP3_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp3::Vp3Decoder::new()) }),
    (&FF_VP4_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp3::Vp3Decoder::new()) }),
    (&FF_VP5_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp5::Vp5Decoder::new()) }),
    (&FF_VP6_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp6::Vp6Decoder::new()) }),
    (&FF_VP6F_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp6::Vp6Decoder::new_flash()) }),
    (&FF_VP8_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp8::Vp8Decoder::new()) }),
    (&FF_VP9_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vp9::Vp9Decoder::new()) }),
    (&FF_VQA_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vqavideo::VqaDecoder::new()) }),
    (&FF_WRAPPED_AVFRAME_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::wrapped_avframe::WrappedAvframeDecoder::new()) }),
    (&FF_WMV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::msmpeg4::Msmpeg4Decoder::new(AV_CODEC_ID_WMV1)) }),
    (&FF_WMV2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::wmv2::Wmv2Decoder::new()) }),
    (&FF_WMV3_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::vc1::Vc1Decoder::new()) }),
    (&FF_WNV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::wnv1::Wnv1Decoder::new()) }),
    (&FF_XAN_WC3_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::xan::XanDecoder::new()) }),
    (&FF_XAN_WC4_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::xxan::XxanDecoder::new()) }),
    (&FF_XPM_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::xpm::XpmDecoder::new()) }),
    (&FF_Y41P_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::y41p::Y41pDecoder::new()) }),
    (&FF_YOP_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::yop::YopDecoder::new()) }),
    (&FF_YUV4_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::yuv4dec::Yuv4Decoder::new()) }),
    (&FF_ZERO12V_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::zero12v::Zero12vDecoder::new()) }),
    (&FF_ZEROCODEC_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::zerocodec::ZeroCodecDecoder::new()) }),
    (&FF_ZLIB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::lcl::LclDecoder::new(AV_CODEC_ID_ZLIB)) }),
    (&FF_ZMBV_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::zmbv::ZmbvDecoder::new()) }),
    (&FF_HDR_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::hdr::HdrDecoder::new()) }),
    (&FF_ASS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::AssSubtitleDecoder::new()) }),
    (&FF_CCAPTION_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::CcDecoder::new()) }),
    (&FF_DVBSUB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dvbsub::DvbSubDecoder::new()) }),
    (&FF_DVDSUB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::dvdsub::DvdSubDecoder::new()) }),
    (&FF_JACOSUB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::JacoSubDecoder::new()) }),
    (&FF_MICRODVD_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::MicroDvdDecoder::new()) }),
    (&FF_MOVTEXT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::movtext::MovTextDecoder::new()) }),
    (&FF_MPL2_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::Mpl2Decoder::new()) }),
    (&FF_PGSSUB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::pgssub::PgsSubDecoder::new()) }),
    (&FF_PJS_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::TextFamilyDecoder::new()) }),
    (&FF_REALTEXT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::RealTextDecoder::new()) }),
    (&FF_SAMI_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::SamiDecoder::new()) }),
    (&FF_SRT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::SrtSubtitleDecoder::new()) }),
    (&FF_STL_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::TextFamilyDecoder::new()) }),
    (&FF_SUBVIEWER_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::SubViewerDecoder::new()) }),
    (&FF_SUBVIEWER1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::TextFamilyDecoder::new()) }),
    (&FF_TEXT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::TextFamilyDecoder::new()) }),
    (&FF_VPLAYER_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::TextFamilyDecoder::new()) }),
    (&FF_WEBVTT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::subtitles::WebVttDecoder::new()) }),
    (&FF_XSUB_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::xsub::XsubDecoder::new()) }),
    (&FF_BINTEXT_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bintext::BinTextDecoder::new()) }),
    (&FF_XBIN_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bintext::BinTextDecoder::new()) }),
    (&FF_IDF_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::bintext::BinTextDecoder::new()) }),
    (&FF_AV1_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::av1::Av1Decoder::new()) }),
    (&FF_VNULL_DECODER, || -> Box<dyn Decoder + Send> { Box::new(crate::null::NullDecoder::new()) }),
];

static ENCODER_FACTORIES: &[(&AVCodec, EncoderFactory)] = &[
    (&FF_A64MULTI_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::a64multi_enc::A64MultiEncoder::new()) }),
    (&FF_A64MULTI5_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::a64multi_enc::A64MultiEncoder::new_5col()) }),
    (&FF_AVRP_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::r210::R210Encoder::new(AV_CODEC_ID_AVRP)) }),
    (&FF_AVUI_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::avui_enc::AvuiEncoder::new()) }),
    (&FF_BITPACKED_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::bitpacked_enc::BitpackedEncoder::new()) }),
    (&FF_CFHD_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::cfhd_enc::CfhdEncoder::new()) }),
    (&FF_CINEPAK_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::cinepak_enc::CinepakEncoder::new()) }),
    (&FF_CLJR_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::cljr_enc::CljrEncoder::new()) }),
    (&FF_DVVIDEO_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::dvenc::DvEncoder::new()) }),
    (&FF_FFVHUFF_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::huffyuv::HuffyuvEncoder::new(AV_CODEC_ID_FFVHUFF)) }),
    (&FF_H261_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::h261::H261Encoder::new()) }),
    (&FF_HUFFYUV_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::huffyuv::HuffyuvEncoder::new(AV_CODEC_ID_HUFFYUV)) }),
    (&FF_MJPEG_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::mjpeg_enc::JpegEncoder::new()) }),
    (&FF_MPEG1VIDEO_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::mpeg12enc::Mpeg12Encoder::new(AV_CODEC_ID_MPEG1VIDEO)) }),
    (&FF_MPEG2VIDEO_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::mpeg12enc::Mpeg12Encoder::new(AV_CODEC_ID_MPEG2VIDEO)) }),
    (&FF_MSRLE_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::msrle_enc::MsrleEncoder::new()) }),
    (&FF_MSVIDEO1_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::msvideo1_enc::Msvideo1Encoder::new()) }),
    (&FF_PDV_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::pdvenc::PdvEncoder::new()) }),
    (&FF_PRORES_KS_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::proresenc_kostya::ProresKostyaEncoder::new()) }),
    (&FF_R10K_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::r210::R210Encoder::new(AV_CODEC_ID_R10K)) }),
    (&FF_R210_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::r210::R210Encoder::new(AV_CODEC_ID_R210)) }),
    (&FF_RAWVIDEO_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::rawvideo::RawvideoEncoder::new()) }),
    (&FF_ROQ_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::roq_video_enc::RoqVideoEncoder::new()) }),
    (&FF_RPZA_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::rpza::RpzaEncoder::new()) }),
    (&FF_SMC_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::smc_enc::SmcEncoder::new()) }),
    (&FF_SPEEDHQ_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::speedhqenc::SpeedHqEncoder::new()) }),
    (&FF_SVQ1_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::svq1enc::Svq1Encoder::new()) }),
    (&FF_TARGA_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::targa::TargaEncoder::new()) }),
    (&FF_UTVIDEO_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::utvideo::UtVideoEncoder::new()) }),
    (&FF_V210_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::v210::V210Encoder::new()) }),
    (&FF_WRAPPED_AVFRAME_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::wrapped_avframe::WrappedAvframeEncoder::new()) }),
    (&FF_Y41P_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::y41p::Y41pEncoder::new()) }),
    (&FF_ZMBV_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::zmbvenc::ZmbvEncoder::new()) }),
    (&FF_VNULL_ENCODER, || -> Box<dyn Encoder + Send> { Box::new(crate::null::NullEncoder::new()) }),
];


// ===========================================================================
// allcodecs.c: av_codec_iterate
// ===========================================================================

/// `av_codec_iterate` (libavcodec/allcodecs.c).
///
/// C: `const AVCodec *av_codec_iterate(void **opaque)`. The C `opaque` is a
/// `void *` holding the list index as `uintptr_t` (starts NULL = 0); on each
/// call it is advanced and the next `codec_list[i]->p` is returned. Rust maps
/// the index to `&mut usize` (start at `0`). Returns `None` once the list is
/// exhausted (C returns NULL).
#[must_use]
pub fn av_codec_iterate(opaque: &mut usize) -> Option<&'static AVCodec> {
    let i = *opaque;
    let c = CODEC_LIST.get(i)?;
    *opaque = i + 1;
    Some(*c)
}

// ===========================================================================
// allcodecs.c: remap_deprecated_codec_id
// ===========================================================================

/// `remap_deprecated_codec_id` (libavcodec/allcodecs.c, C `static`).
///
/// The upstream switch is empty since the last major bump (only
/// `default: return id;`) but is kept as the indirection point for future
/// codec-id deprecations. Currently the identity.
#[allow(clippy::match_wildcard_for_single_variants)]
fn remap_deprecated_codec_id(id: i32) -> i32 {
    match id {
        // This is for future deprecated codec ids, its empty since
        // last major bump but will fill up again over time, please don't remove it
        _ => id,
    }
}

// ===========================================================================
// codec_internal.h: ff_codec_is_encoder / ff_codec_is_decoder
// ===========================================================================

/// `ff_codec_is_encoder` (libavcodec/codec_internal.h, static inline).
///
/// C: `return !codec->is_decoder;` (int). Rust uses `bool`; the argument is
/// non-NULL (C documents "Must not be called with a NULL AVCodec*").
#[must_use]
pub fn ff_codec_is_encoder(codec: &AVCodec) -> bool {
    !matches!(codec.kind, AVCodecKind::Decoder)
}

/// `ff_codec_is_decoder` (libavcodec/codec_internal.h, static inline).
///
/// C: `return codec->is_decoder;` (int). Rust uses `bool`.
#[must_use]
pub fn ff_codec_is_decoder(codec: &AVCodec) -> bool {
    matches!(codec.kind, AVCodecKind::Decoder)
}

// ===========================================================================
// utils.c: av_codec_is_encoder / av_codec_is_decoder (public API)
// ===========================================================================

/// `av_codec_is_encoder` (libavcodec/utils.c).
///
/// C: `return codec && !codec->is_decoder;` - a non-zero number if codec is
/// an encoder, zero otherwise (including NULL). Rust: `bool`, NULL -> `false`.
#[must_use]
pub fn av_codec_is_encoder(codec: Option<&AVCodec>) -> bool {
    codec.is_some_and(ff_codec_is_encoder)
}

/// `av_codec_is_decoder` (libavcodec/utils.c).
///
/// C: `return codec && codec->is_decoder;` - a non-zero number if codec is a
/// decoder, zero otherwise (including NULL). Rust: `bool`, NULL -> `false`.
#[must_use]
pub fn av_codec_is_decoder(codec: Option<&AVCodec>) -> bool {
    codec.is_some_and(ff_codec_is_decoder)
}

// ===========================================================================
// allcodecs.c: find_codec / avcodec_find_encoder / avcodec_find_decoder
// ===========================================================================

/// `find_codec` (libavcodec/allcodecs.c, C `static`).
///
/// Made `pub` here so the experimental-fallback semantics are reachable from
/// integration tests; upstream marks it `static`. Searches [`CODEC_LIST`]
/// with the encoder/decoder predicate `x` ([`ff_codec_is_encoder`] /
/// [`ff_codec_is_decoder`]).
///
/// Returns the first codec whose `id` matches (after
/// [`remap_deprecated_codec_id`]) for which `x` holds, **preferring
/// non-experimental codecs**: the first `AV_CODEC_CAP_EXPERIMENTAL` match is
/// remembered and returned only if no non-experimental match exists.
#[must_use]
pub fn find_codec(id: i32, x: fn(&AVCodec) -> bool) -> Option<&'static AVCodec> {
    find_codec_in(CODEC_LIST, id, x)
}

/// Rust-only test hook: [`find_codec`] over an arbitrary list. The C
/// algorithm is ported literally:
///
/// ```c
/// static const AVCodec *find_codec(enum AVCodecID id, int (*x)(const AVCodec *))
/// {
///     const AVCodec *p, *experimental = NULL;
///     void *i = 0;
///     id = remap_deprecated_codec_id(id);
///     while ((p = av_codec_iterate(&i))) {
///         if (!x(p)) continue;
///         if (p->id == id) {
///             if (p->capabilities & AV_CODEC_CAP_EXPERIMENTAL && !experimental)
///                 experimental = p;
///             else
///                 return p;
///         }
///     }
///     return experimental;
/// }
/// ```
#[must_use]
pub fn find_codec_in(
    list: &[&'static AVCodec],
    id: i32,
    x: fn(&AVCodec) -> bool,
) -> Option<&'static AVCodec> {
    let id = remap_deprecated_codec_id(id);
    let mut experimental: Option<&'static AVCodec> = None;
    for &p in list {
        if !x(p) {
            continue;
        }
        if p.id == id {
            if p.capabilities & AV_CODEC_CAP_EXPERIMENTAL != 0 && experimental.is_none() {
                experimental = Some(p);
            } else {
                return Some(p);
            }
        }
    }
    experimental
}

/// `avcodec_find_encoder` (libavcodec/allcodecs.c).
///
/// `find_codec(id, ff_codec_is_encoder)`.
#[must_use]
pub fn avcodec_find_encoder(id: i32) -> Option<&'static AVCodec> {
    find_codec(id, ff_codec_is_encoder)
}

/// `avcodec_find_decoder` (libavcodec/allcodecs.c).
///
/// `find_codec(id, ff_codec_is_decoder)`.
#[must_use]
pub fn avcodec_find_decoder(id: i32) -> Option<&'static AVCodec> {
    find_codec(id, ff_codec_is_decoder)
}

// ===========================================================================
// allcodecs.c: find_codec_by_name / avcodec_find_*_by_name
// ===========================================================================

/// `find_codec_by_name` (libavcodec/allcodecs.c, C `static`).
///
/// Made `pub` here for testability; upstream marks it `static`. `name` is
/// NULL-able (C: `if (!name) return NULL;`); matching is case-sensitive
/// exact `strcmp` against `p->name`, filtered by the predicate `x`.
#[must_use]
pub fn find_codec_by_name(
    name: Option<&str>,
    x: fn(&AVCodec) -> bool,
) -> Option<&'static AVCodec> {
    find_codec_by_name_in(CODEC_LIST, name, x)
}

/// Rust-only test hook: [`find_codec_by_name`] over an arbitrary list.
///
/// ```c
/// static const AVCodec *find_codec_by_name(const char *name, int (*x)(const AVCodec *))
/// {
///     void *i = 0;
///     const AVCodec *p;
///     if (!name) return NULL;
///     while ((p = av_codec_iterate(&i))) {
///         if (!x(p)) continue;
///         if (strcmp(name, p->name) == 0) return p;
///     }
///     return NULL;
/// }
/// ```
#[must_use]
pub fn find_codec_by_name_in(
    list: &[&'static AVCodec],
    name: Option<&str>,
    x: fn(&AVCodec) -> bool,
) -> Option<&'static AVCodec> {
    let name = name?;
    for &p in list {
        if !x(p) {
            continue;
        }
        if p.name == name {
            return Some(p);
        }
    }
    None
}

/// `avcodec_find_encoder_by_name` (libavcodec/allcodecs.c).
///
/// `find_codec_by_name(name, ff_codec_is_encoder)`.
#[must_use]
pub fn avcodec_find_encoder_by_name(name: Option<&str>) -> Option<&'static AVCodec> {
    find_codec_by_name(name, ff_codec_is_encoder)
}

/// `avcodec_find_decoder_by_name` (libavcodec/allcodecs.c).
///
/// `find_codec_by_name(name, ff_codec_is_decoder)`.
#[must_use]
pub fn avcodec_find_decoder_by_name(name: Option<&str>) -> Option<&'static AVCodec> {
    find_codec_by_name(name, ff_codec_is_decoder)
}

// ===========================================================================
// Registration layer (Rust-idiomatic; see module docs)
// ===========================================================================

/// Register every ported decoder and encoder on `registry`.
///
/// Decoders and encoders are registered in upstream `codec_list` order so
/// that `CodecRegistry`'s first-match semantics agree with C's
/// `avcodec_find_decoder/encoder`. This is the runtime-registry analogue of
/// C's static `codec_list[]` + `avcodec_alloc_context3` instantiation.
pub fn register_video_codecs(registry: &mut CodecRegistry) {
    for &(codec, factory) in DECODER_FACTORIES {
        registry.register_decoder(codec.id, factory);
    }
    for &(codec, factory) in ENCODER_FACTORIES {
        registry.register_encoder(codec.id, factory);
    }
}

/// Convenience: a fresh [`CodecRegistry`] with every ported codec registered
/// (see [`register_video_codecs`]).
#[must_use]
pub fn video_codec_registry() -> CodecRegistry {
    let mut registry = CodecRegistry::new();
    register_video_codecs(&mut registry);
    registry
}
