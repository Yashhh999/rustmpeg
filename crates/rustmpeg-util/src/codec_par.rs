//! `AVCodecParameters` and coded stream side data - literal port of
//! `libavcodec/codec_par.c` and the `AVPacketSideData` helpers of
//! `libavcodec/packet.c` (FFmpeg release/9.1).
//!
//! Ported functions:
//! * `packet.c`: [`av_packet_side_data_get`], [`av_packet_side_data_add`],
//!   [`av_packet_side_data_new`], [`av_packet_side_data_remove`],
//!   [`av_packet_side_data_free`], [`av_packet_side_data_name`], and the
//!   `AVPacketSideDataType` enum values ([`AV_PKT_DATA_PALETTE`] ..
//!   [`AV_PKT_DATA_GAIN_MAP_PARAMS`], [`AV_PKT_DATA_NB`]).
//! * `codec_par.c`: `codec_parameters_reset()`,
//!   `codec_parameters_copy_side_data()`, [`avcodec_parameters_alloc`],
//!   [`avcodec_parameters_free`], [`avcodec_parameters_copy`].
//!
//! # Why this lives in `rustmpeg-util`
//!
//! The port's codec-core `AVCodecParameters` documented two shared-model gaps:
//! it had no `coded_side_data` field, and its `ch_layout` was a mask+count
//! pair that loses the `AVChannelLayout` order and custom channel map. This
//! module is the canonical order-preserving model: `ch_layout` is the full
//! [`AVChannelLayout`] and `coded_side_data` is a `Vec<AVPacketSideData>`
//! (the C pair `AVPacketSideData *coded_side_data; int nb_coded_side_data`).
//!
//! # Rust model
//!
//! * `AVPacketSideData.data` + `size` are one `Vec<u8>`; [`AVPacketSideData::size`]
//!   returns its length. Cloning an `AVPacketSideData` is a deep copy of the
//!   payload (C's `codec_parameters_copy_side_data` uses `av_memdup`).
//! * `AVCodecParameters.extradata` + `extradata_size` are one `Vec<u8>`.
//! * `AVCodecParameters.coded_side_data` + `nb_coded_side_data` are one
//!   `Vec<AVPacketSideData>`.
//! * `codec_parameters_reset()` is public here (it is `static` upstream) because
//!   the allocator is defined in terms of it.
//! * `av_packet_side_data_add()`'s `flags` argument is accepted and ignored,
//!   exactly like the 9.1 implementation (`packet_side_data_add()` ignores it).
//!
//! # Documented limits
//!
//! * The zero tail of `AV_INPUT_BUFFER_PADDING_SIZE` bytes after `extradata`
//!   and side-data payloads is not stored: readers zero-fill past the end.
//! * `av_packet_side_data_new()` zero-fills the payload. C 9.1 calls
//!   `av_malloc(size + AV_INPUT_BUFFER_PADDING_SIZE)` and only zeroes the
//!   padding, leaving the payload uninitialized; safe Rust has no
//!   uninitialized bytes. The deterministic zero fill matches the
//!   packet-level `av_packet_new_side_data()` (which uses `av_mallocz`).
//! * `AVERROR(ENOMEM)` paths are unreachable with `Vec`; the copying helpers
//!   return `0` on success and never fail.
//! * `codec_parameters_copy()` stores the logical `extradata_size` bytes only;
//!   C allocates `extradata_size + AV_INPUT_BUFFER_PADDING_SIZE` when
//!   `src->extradata` is non-NULL (even for a zero size).

use crate::frame::frame_color::{
    AVCHROMA_LOC_UNSPECIFIED, AVCOL_PRI_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED,
    AVCOL_TRC_UNSPECIFIED,
};
use crate::frame::{AVChannelLayout, AV_CHANNEL_ORDER_UNSPEC};
use crate::rational::AVRational;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
pub const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `INT_MAX` (the cap checked by `packet_side_data_add()`).
const INT_MAX: usize = i32::MAX as usize;

/// `AVMEDIA_TYPE_UNKNOWN` (libavutil/avutil.h).
pub const AVMEDIA_TYPE_UNKNOWN: i32 = -1;

/// `AV_CODEC_ID_NONE` (libavcodec/codec_id.h).
pub const AV_CODEC_ID_NONE: i32 = 0;

/// `AV_FIELD_UNKNOWN` (libavutil/pixfmt.h).
pub const AV_FIELD_UNKNOWN: i32 = 0;

/// `AV_PROFILE_UNKNOWN` (libavcodec/defs.h).
pub const AV_PROFILE_UNKNOWN: i32 = -99;

/// `AV_LEVEL_UNKNOWN` (libavcodec/defs.h).
pub const AV_LEVEL_UNKNOWN: i32 = -99;

/// `AVALPHA_MODE_UNSPECIFIED` (libavutil/pixfmt.h).
pub const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
/// `AVALPHA_MODE_PREMULTIPLIED`.
pub const AVALPHA_MODE_PREMULTIPLIED: i32 = 1;
/// `AVALPHA_MODE_STRAIGHT`.
pub const AVALPHA_MODE_STRAIGHT: i32 = 2;
/// `AVALPHA_MODE_NB` (not part of the ABI).
pub const AVALPHA_MODE_NB: i32 = 3;

// --------------------------------------------- enum AVPacketSideDataType
//
// Values are the positional enum values of libavcodec/packet.h in release/9.1.

/// `AV_PKT_DATA_PALETTE`.
pub const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AV_PKT_DATA_NEW_EXTRADATA`.
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;
/// `AV_PKT_DATA_PARAM_CHANGE`.
pub const AV_PKT_DATA_PARAM_CHANGE: i32 = 2;
/// `AV_PKT_DATA_H263_MB_INFO`.
pub const AV_PKT_DATA_H263_MB_INFO: i32 = 3;
/// `AV_PKT_DATA_REPLAYGAIN`.
pub const AV_PKT_DATA_REPLAYGAIN: i32 = 4;
/// `AV_PKT_DATA_DISPLAYMATRIX`.
pub const AV_PKT_DATA_DISPLAYMATRIX: i32 = 5;
/// `AV_PKT_DATA_STEREO3D`.
pub const AV_PKT_DATA_STEREO3D: i32 = 6;
/// `AV_PKT_DATA_AUDIO_SERVICE_TYPE`.
pub const AV_PKT_DATA_AUDIO_SERVICE_TYPE: i32 = 7;
/// `AV_PKT_DATA_QUALITY_STATS`.
pub const AV_PKT_DATA_QUALITY_STATS: i32 = 8;
/// `AV_PKT_DATA_FALLBACK_TRACK`.
pub const AV_PKT_DATA_FALLBACK_TRACK: i32 = 9;
/// `AV_PKT_DATA_CPB_PROPERTIES`.
pub const AV_PKT_DATA_CPB_PROPERTIES: i32 = 10;
/// `AV_PKT_DATA_SKIP_SAMPLES`.
pub const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;
/// `AV_PKT_DATA_JP_DUALMONO`.
pub const AV_PKT_DATA_JP_DUALMONO: i32 = 12;
/// `AV_PKT_DATA_STRINGS_METADATA`.
pub const AV_PKT_DATA_STRINGS_METADATA: i32 = 13;
/// `AV_PKT_DATA_SUBTITLE_POSITION`.
pub const AV_PKT_DATA_SUBTITLE_POSITION: i32 = 14;
/// `AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL`.
pub const AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL: i32 = 15;
/// `AV_PKT_DATA_WEBVTT_IDENTIFIER`.
pub const AV_PKT_DATA_WEBVTT_IDENTIFIER: i32 = 16;
/// `AV_PKT_DATA_WEBVTT_SETTINGS`.
pub const AV_PKT_DATA_WEBVTT_SETTINGS: i32 = 17;
/// `AV_PKT_DATA_METADATA_UPDATE`.
pub const AV_PKT_DATA_METADATA_UPDATE: i32 = 18;
/// `AV_PKT_DATA_MPEGTS_STREAM_ID`.
pub const AV_PKT_DATA_MPEGTS_STREAM_ID: i32 = 19;
/// `AV_PKT_DATA_MASTERING_DISPLAY_METADATA`.
pub const AV_PKT_DATA_MASTERING_DISPLAY_METADATA: i32 = 20;
/// `AV_PKT_DATA_SPHERICAL`.
pub const AV_PKT_DATA_SPHERICAL: i32 = 21;
/// `AV_PKT_DATA_CONTENT_LIGHT_LEVEL`.
pub const AV_PKT_DATA_CONTENT_LIGHT_LEVEL: i32 = 22;
/// `AV_PKT_DATA_A53_CC`.
pub const AV_PKT_DATA_A53_CC: i32 = 23;
/// `AV_PKT_DATA_ENCRYPTION_INIT_INFO`.
pub const AV_PKT_DATA_ENCRYPTION_INIT_INFO: i32 = 24;
/// `AV_PKT_DATA_ENCRYPTION_INFO`.
pub const AV_PKT_DATA_ENCRYPTION_INFO: i32 = 25;
/// `AV_PKT_DATA_AFD`.
pub const AV_PKT_DATA_AFD: i32 = 26;
/// `AV_PKT_DATA_PRFT`.
pub const AV_PKT_DATA_PRFT: i32 = 27;
/// `AV_PKT_DATA_ICC_PROFILE`.
pub const AV_PKT_DATA_ICC_PROFILE: i32 = 28;
/// `AV_PKT_DATA_DOVI_CONF`.
pub const AV_PKT_DATA_DOVI_CONF: i32 = 29;
/// `AV_PKT_DATA_S12M_TIMECODE`.
pub const AV_PKT_DATA_S12M_TIMECODE: i32 = 30;
/// `AV_PKT_DATA_DYNAMIC_HDR10_PLUS`.
pub const AV_PKT_DATA_DYNAMIC_HDR10_PLUS: i32 = 31;
/// `AV_PKT_DATA_IAMF_MIX_GAIN_PARAM`.
pub const AV_PKT_DATA_IAMF_MIX_GAIN_PARAM: i32 = 32;
/// `AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM`.
pub const AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM: i32 = 33;
/// `AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM`.
pub const AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM: i32 = 34;
/// `AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT`.
pub const AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT: i32 = 35;
/// `AV_PKT_DATA_FRAME_CROPPING`.
pub const AV_PKT_DATA_FRAME_CROPPING: i32 = 36;
/// `AV_PKT_DATA_LCEVC`.
pub const AV_PKT_DATA_LCEVC: i32 = 37;
/// `AV_PKT_DATA_3D_REFERENCE_DISPLAYS`.
pub const AV_PKT_DATA_3D_REFERENCE_DISPLAYS: i32 = 38;
/// `AV_PKT_DATA_RTCP_SR`.
pub const AV_PKT_DATA_RTCP_SR: i32 = 39;
/// `AV_PKT_DATA_EXIF`.
pub const AV_PKT_DATA_EXIF: i32 = 40;
/// `AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5`.
pub const AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5: i32 = 41;
/// `AV_PKT_DATA_HEVC_CONF`.
pub const AV_PKT_DATA_HEVC_CONF: i32 = 42;
/// `AV_PKT_DATA_GAIN_MAP_PARAMS`.
pub const AV_PKT_DATA_GAIN_MAP_PARAMS: i32 = 43;
/// `AV_PKT_DATA_NB`.
pub const AV_PKT_DATA_NB: i32 = 44;

/// `AVPacketSideData`: one coded/stream/packet side-data entry.
///
/// C fields: `uint8_t *data; size_t size; enum AVPacketSideDataType type;`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AVPacketSideData {
    /// `enum AVPacketSideDataType`.
    pub type_: i32,
    /// `data`/`size` payload bytes.
    pub data: Vec<u8>,
}

impl AVPacketSideData {
    /// Convenience constructor equivalent to filling a C entry by hand.
    #[must_use]
    pub fn new(type_: i32, data: Vec<u8>) -> Self {
        Self { type_, data }
    }

    /// The C `size` field.
    #[must_use]
    pub fn size(&self) -> usize {
        self.data.len()
    }
}

/// `av_packet_side_data_name()` (libavcodec/packet.c): the human-readable
/// name for a side-data type, or `None` for an unknown type.
#[must_use]
pub fn av_packet_side_data_name(type_: i32) -> Option<&'static str> {
    Some(match type_ {
        AV_PKT_DATA_PALETTE => "Palette",
        AV_PKT_DATA_NEW_EXTRADATA => "New Extradata",
        AV_PKT_DATA_PARAM_CHANGE => "Param Change",
        AV_PKT_DATA_H263_MB_INFO => "H263 MB Info",
        AV_PKT_DATA_REPLAYGAIN => "Replay Gain",
        AV_PKT_DATA_DISPLAYMATRIX => "Display Matrix",
        AV_PKT_DATA_STEREO3D => "Stereo 3D",
        AV_PKT_DATA_AUDIO_SERVICE_TYPE => "Audio Service Type",
        AV_PKT_DATA_QUALITY_STATS => "Quality stats",
        AV_PKT_DATA_FALLBACK_TRACK => "Fallback track",
        AV_PKT_DATA_CPB_PROPERTIES => "CPB properties",
        AV_PKT_DATA_SKIP_SAMPLES => "Skip Samples",
        AV_PKT_DATA_JP_DUALMONO => "JP Dual Mono",
        AV_PKT_DATA_STRINGS_METADATA => "Strings Metadata",
        AV_PKT_DATA_SUBTITLE_POSITION => "Subtitle Position",
        AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL => "Matroska BlockAdditional",
        AV_PKT_DATA_WEBVTT_IDENTIFIER => "WebVTT ID",
        AV_PKT_DATA_WEBVTT_SETTINGS => "WebVTT Settings",
        AV_PKT_DATA_METADATA_UPDATE => "Metadata Update",
        AV_PKT_DATA_MPEGTS_STREAM_ID => "MPEGTS Stream ID",
        AV_PKT_DATA_MASTERING_DISPLAY_METADATA => "Mastering display metadata",
        AV_PKT_DATA_CONTENT_LIGHT_LEVEL => "Content light level metadata",
        AV_PKT_DATA_SPHERICAL => "Spherical Mapping",
        AV_PKT_DATA_A53_CC => "A53 Closed Captions",
        AV_PKT_DATA_ENCRYPTION_INIT_INFO => "Encryption initialization data",
        AV_PKT_DATA_ENCRYPTION_INFO => "Encryption info",
        AV_PKT_DATA_AFD => "Active Format Description data",
        AV_PKT_DATA_PRFT => "Producer Reference Time",
        AV_PKT_DATA_ICC_PROFILE => "ICC Profile",
        AV_PKT_DATA_DOVI_CONF => "DOVI configuration record",
        AV_PKT_DATA_S12M_TIMECODE => "SMPTE ST 12-1:2014 timecode",
        AV_PKT_DATA_DYNAMIC_HDR10_PLUS => "HDR10+ Dynamic Metadata (SMPTE 2094-40)",
        AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5 => "HDR Dynamic Metadata (SMPTE 2094-50)",
        AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT => "Ambient viewing environment",
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM => "IAMF Mix Gain Parameter Data",
        AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM => "IAMF Demixing Info Parameter Data",
        AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM => "IAMF Recon Gain Info Parameter Data",
        AV_PKT_DATA_FRAME_CROPPING => "Frame Cropping",
        AV_PKT_DATA_LCEVC => "LCEVC NAL data",
        AV_PKT_DATA_3D_REFERENCE_DISPLAYS => "3D Reference Displays Info",
        AV_PKT_DATA_RTCP_SR => "RTCP Sender Report",
        AV_PKT_DATA_EXIF => "EXIF metadata",
        AV_PKT_DATA_HEVC_CONF => "HEVC enhancement-layer decoder configuration",
        AV_PKT_DATA_GAIN_MAP_PARAMS => "Gain Map Parameters",
        _ => return None,
    })
}

/// `av_packet_side_data_get()`: first entry of `type_`, or `None`.
#[must_use]
pub fn av_packet_side_data_get(
    sd: &[AVPacketSideData],
    type_: i32,
) -> Option<&AVPacketSideData> {
    sd.iter().find(|entry| entry.type_ == type_)
}

/// `av_packet_side_data_add()` (through `packet_side_data_add()`): replace the
/// first entry of `type_`, otherwise append.
///
/// `flags` is ignored, as in release/9.1. Returns `None` only when the array
/// already holds `INT_MAX` entries.
pub fn av_packet_side_data_add(
    psd: &mut Vec<AVPacketSideData>,
    type_: i32,
    data: Vec<u8>,
    _flags: i32,
) -> Option<&mut AVPacketSideData> {
    if let Some(i) = psd.iter().position(|entry| entry.type_ == type_) {
        psd[i].data = data;
        return psd.get_mut(i);
    }
    let nb_sd = psd.len();
    if nb_sd == INT_MAX {
        return None;
    }
    psd.push(AVPacketSideData { type_, data });
    psd.last_mut()
}

/// `av_packet_side_data_new()`: allocate a zeroed entry of `size` bytes
/// through [`av_packet_side_data_add`].
pub fn av_packet_side_data_new(
    psd: &mut Vec<AVPacketSideData>,
    type_: i32,
    size: usize,
    flags: i32,
) -> Option<&mut AVPacketSideData> {
    if size > usize::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
        return None;
    }
    av_packet_side_data_add(psd, type_, vec![0u8; size], flags)
}

/// `av_packet_side_data_remove()`: remove the last entry of `type_`, moving
/// the last array element into its slot.
pub fn av_packet_side_data_remove(sd: &mut Vec<AVPacketSideData>, type_: i32) {
    let mut nb_sd = sd.len();
    for i in (0..nb_sd).rev() {
        if sd[i].type_ != type_ {
            continue;
        }
        nb_sd -= 1;
        sd.swap(i, nb_sd);
        break;
    }
    sd.truncate(nb_sd);
}

/// `av_packet_side_data_free()`: drop every entry and reset the count.
pub fn av_packet_side_data_free(psd: &mut Vec<AVPacketSideData>) {
    psd.clear();
}

/// `codec_parameters_copy_side_data()` (`static` in libavcodec/codec_par.c):
/// replace `dst` with a deep copy of `src`. A `None` source leaves `dst`
/// untouched, like the C `if (!src) return 0;` check.
pub fn codec_parameters_copy_side_data(
    dst: &mut Vec<AVPacketSideData>,
    src: Option<&[AVPacketSideData]>,
) -> i32 {
    let Some(src) = src else { return 0 };
    dst.clear();
    dst.reserve(src.len());
    for src_sd in src {
        dst.push(AVPacketSideData {
            type_: src_sd.type_,
            data: src_sd.data.clone(),
        });
    }
    0
}

/// `AVCodecParameters` (libavcodec/codec_par.h, release/9.1 field order).
///
/// Includes `coded_side_data` and the full order-aware `ch_layout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AVCodecParameters {
    /// `enum AVMediaType codec_type`.
    pub codec_type: i32,
    /// `enum AVCodecID codec_id`.
    pub codec_id: i32,
    /// `uint32_t codec_tag`.
    pub codec_tag: u32,
    /// `uint8_t *extradata` + `int extradata_size`.
    pub extradata: Vec<u8>,
    /// `AVPacketSideData *coded_side_data` + `int nb_coded_side_data`.
    pub coded_side_data: Vec<AVPacketSideData>,
    /// `int format` (video: AVPixelFormat, audio: AVSampleFormat).
    pub format: i32,
    /// `int64_t bit_rate`.
    pub bit_rate: i64,
    /// `int bits_per_coded_sample`.
    pub bits_per_coded_sample: i32,
    /// `int bits_per_raw_sample`.
    pub bits_per_raw_sample: i32,
    /// `int profile`.
    pub profile: i32,
    /// `int level`.
    pub level: i32,
    /// `int width`.
    pub width: i32,
    /// `int height`.
    pub height: i32,
    /// `AVRational sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
    /// `AVRational framerate`.
    pub framerate: AVRational,
    /// `enum AVFieldOrder field_order`.
    pub field_order: i32,
    /// `enum AVColorRange color_range`.
    pub color_range: i32,
    /// `enum AVColorPrimaries color_primaries`.
    pub color_primaries: i32,
    /// `enum AVColorTransferCharacteristic color_trc`.
    pub color_trc: i32,
    /// `enum AVColorSpace color_space`.
    pub color_space: i32,
    /// `enum AVChromaLocation chroma_location`.
    pub chroma_location: i32,
    /// `int video_delay`.
    pub video_delay: i32,
    /// `AVChannelLayout ch_layout` (full order/map model).
    pub ch_layout: AVChannelLayout,
    /// `int sample_rate`.
    pub sample_rate: i32,
    /// `int block_align`.
    pub block_align: i32,
    /// `int frame_size`.
    pub frame_size: i32,
    /// `int initial_padding`.
    pub initial_padding: i32,
    /// `int trailing_padding`.
    pub trailing_padding: i32,
    /// `int seek_preroll`.
    pub seek_preroll: i32,
    /// `enum AVAlphaMode alpha_mode`.
    pub alpha_mode: i32,
}

impl Default for AVCodecParameters {
    /// The state produced by `avcodec_parameters_alloc()`: `memset(0)`
    /// followed by the reset fix-ups.
    fn default() -> Self {
        avcodec_parameters_alloc()
    }
}

/// `avcodec_parameters_alloc()`: a reset parameter struct.
///
/// C returns `NULL` when `av_mallocz` fails; Rust allocation failure aborts,
/// so this is infallible.
#[must_use]
pub fn avcodec_parameters_alloc() -> AVCodecParameters {
    AVCodecParameters {
        codec_type: AVMEDIA_TYPE_UNKNOWN,
        codec_id: AV_CODEC_ID_NONE,
        codec_tag: 0,
        extradata: Vec::new(),
        coded_side_data: Vec::new(),
        format: -1,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        bits_per_raw_sample: 0,
        profile: AV_PROFILE_UNKNOWN,
        level: AV_LEVEL_UNKNOWN,
        width: 0,
        height: 0,
        sample_aspect_ratio: AVRational::new(0, 1),
        framerate: AVRational::new(0, 1),
        field_order: AV_FIELD_UNKNOWN,
        color_range: AVCOL_RANGE_UNSPECIFIED,
        color_primaries: AVCOL_PRI_UNSPECIFIED,
        color_trc: AVCOL_TRC_UNSPECIFIED,
        color_space: AVCOL_SPC_UNSPECIFIED,
        chroma_location: AVCHROMA_LOC_UNSPECIFIED,
        video_delay: 0,
        ch_layout: AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            ..AVChannelLayout::default()
        },
        sample_rate: 0,
        block_align: 0,
        frame_size: 0,
        initial_padding: 0,
        trailing_padding: 0,
        seek_preroll: 0,
        alpha_mode: AVALPHA_MODE_UNSPECIFIED,
    }
}

/// `codec_parameters_reset()` (`static` in libavcodec/codec_par.c): free the
/// owned members, `memset(0)` and restore the documented defaults.
pub fn codec_parameters_reset(par: &mut AVCodecParameters) {
    // C: av_freep(&par->extradata);
    //    av_channel_layout_uninit(&par->ch_layout);
    //    av_packet_side_data_free(&par->coded_side_data, &par->nb_coded_side_data);
    //    memset(par, 0, sizeof(*par));
    //    par->codec_type = AVMEDIA_TYPE_UNKNOWN; ...
    *par = avcodec_parameters_alloc();
}

/// `avcodec_parameters_free()`: reset and clear the pointer.
pub fn avcodec_parameters_free(par: &mut Option<AVCodecParameters>) {
    if let Some(p) = par {
        codec_parameters_reset(p);
    }
    *par = None;
}

/// `avcodec_parameters_copy()`: deep-copy `src` into `dst`, including
/// `coded_side_data` and the full `AVChannelLayout`.
///
/// # Errors
///
/// Returns `0` on success. The C `AVERROR(ENOMEM)` paths cannot fail with
/// Rust `Vec`; kept as `i32` for a literal signature.
pub fn avcodec_parameters_copy(dst: &mut AVCodecParameters, src: &AVCodecParameters) -> i32 {
    codec_parameters_reset(dst);
    *dst = src.clone();

    dst.ch_layout = AVChannelLayout::default();
    dst.extradata = Vec::new();
    dst.coded_side_data = Vec::new();

    if !src.extradata.is_empty() {
        dst.extradata.clone_from(&src.extradata);
    }

    let ret = codec_parameters_copy_side_data(&mut dst.coded_side_data, Some(&src.coded_side_data));
    if ret < 0 {
        return ret;
    }

    dst.ch_layout = src.ch_layout.copy();

    0
}
