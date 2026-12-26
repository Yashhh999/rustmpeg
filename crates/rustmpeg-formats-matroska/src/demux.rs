//! Matroska demuxer — port of `matroskadec.c`:
//! probe, EBML header, Info (TimestampScale/Duration), Tracks
//! (video/audio/colour/encodings/flags, CodecID mapping and codec-specific
//! extradata handling, see `build_streams`), Clusters
//! with SimpleBlock/BlockGroup (lacing: none/Xiph/fixed/EBML, block
//! duration, discard padding, block additions), timestamp rescaling via
//! TimestampScale, Cues (stored for [`MatroskaDemuxer::read_seek`]),
//! SeekHead, content encodings, Chapters and Tags (Tag/SimpleTag/Targets
//! exported into format, stream and chapter metadata, see [`crate::tags`])
//! and Attachments (AttachedFile streams with attached pictures, see
//! [`crate::attachments`]).
//!
//! `V_MS/VFW/FOURCC` and `A_MS/ACM` codec private data are parsed through
//! [`crate::riff`] (`ff_codec_bmp_tags`/`ff_codec_movvideo_tags`/
//! `ff_codec_movaudio_tags`/`ff_codec_wav_tags` and `ff_get_wav_header`);
//! `V_QUICKTIME`/`A_QUICKTIME` use `get_qt_codec()` and
//! [`crate::qtpalette::ff_get_qtpalette`]. Content encodings support header
//! stripping, zlib and LZO ([`crate::lzo`]).
//!
//! The `webm_dash_manifest` demuxer mode is implemented by
//! [`MatroskaDemuxer::webm_dash_manifest_read_header`] and the wrapper
//! [`crate::webmdashdemux::WebmDashManifestDemuxer`].
//!
//! Documented limits (see `AUDIT.md`): no coded side data in the local
//! `AVStream` (colour mastering, projection, stereo3d, DoVi), no BZLIB
//! content encoding (LZO, zlib and header stripping are supported), no
//! RealAudio reassembly.

use crate::attachments::{self, MatroskaAttachment};
use crate::codec_tags::mkv_codec_id_from_string;
use crate::ebml::{read_id, read_size, read_uint};
use crate::lzo::AV_LZO_OUTPUT_FULL;
use crate::riff::{
    ff_codec_get_id, ff_get_wav_header, mktag, BMP_TAGS, MOV_AUDIO_TAGS, MOV_VIDEO_TAGS,
};
use crate::tags::{
    convert_tag, dict_set_timestamp, list_set, MatroskaTag, MatroskaTagTarget, MatroskaTags,
    Metadata,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{field_order, ChannelLayout};
use rustmpeg_codec_core::mpeg4audio::FF_MPEG4AUDIO_SAMPLE_RATES;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat};
use rustmpeg_format_core::seek::{
    ff_add_index_entry, ff_index_search_timestamp, AVIndexEntry, AVINDEX_KEYFRAME,
};
use rustmpeg_util::opt::{av_dict_set, format_g};
use rustmpeg_util::{AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket};

pub const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h): a valid EBML header without a
/// recognised doctype still scores as an extension match.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

// EBML / Matroska IDs (libavformat/matroska.h)
pub const ID_EBML_HEADER: u32 = 0x1A45_DFA3;
pub const ID_SEGMENT: u32 = 0x1853_8067;
pub const ID_INFO: u32 = 0x1549_A966;
pub const ID_TRACKS: u32 = 0x1654_AE6B;
pub const ID_CLUSTER: u32 = 0x1F43_B675;
pub const ID_SEEKHEAD: u32 = 0x114D_9B74;
pub const ID_CUES: u32 = 0x1C53_BB6B;
pub const ID_ATTACHMENTS: u32 = 0x1941_A469;
pub const ID_CHAPTERS: u32 = 0x1043_A770;

const ID_EBML_VERSION: u32 = 0x4286;
const ID_EBML_READ_VERSION: u32 = 0x42F7;
const ID_EBML_MAX_ID_LENGTH: u32 = 0x42F2;
const ID_EBML_MAX_SIZE_LENGTH: u32 = 0x42F3;
const ID_DOCTYPE: u32 = 0x4282;
const ID_DOCTYPE_READ_VERSION: u32 = 0x4285;

const ID_TIMESTAMP_SCALE: u32 = 0x2AD7_B1;
pub const ID_DURATION: u32 = 0x4489;
const ID_TITLE: u32 = 0x7BA9;
const ID_MUXINGAPP: u32 = 0x4D80;
const ID_WRITINGAPP: u32 = 0x5741;
pub const ID_DATEUTC: u32 = 0x4461;
const ID_SEGMENT_UID: u32 = 0x73A4;

// Tracks
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_UID: u32 = 0x73C5;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_CODECID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_CODEC_DELAY: u32 = 0x56AA;
const ID_SEEK_PREROLL: u32 = 0x56BB;
const ID_TRACK_LANGUAGE: u32 = 0x22B59C;
const ID_TRACK_NAME: u32 = 0x536E;
const ID_TRACK_DEFAULT_DURATION: u32 = 0x23E383;
const ID_TRACK_TIMECODE_SCALE: u32 = 0x23314F;
const ID_TRACK_FLAG_COMMENTARY: u32 = 0x55AF;
const ID_TRACK_FLAG_DEFAULT: u32 = 0x88;
const ID_TRACK_FLAG_FORCED: u32 = 0x55AA;
const ID_TRACK_FLAG_HEARING_IMPAIRED: u32 = 0x55AB;
const ID_TRACK_FLAG_VISUAL_IMPAIRED: u32 = 0x55AC;
const ID_TRACK_FLAG_TEXT_DESCRIPTIONS: u32 = 0x55AD;
const ID_TRACK_FLAG_ORIGINAL: u32 = 0x55AE;
const ID_TRACK_MAX_BLOCK_ADDITION_ID: u32 = 0x55EE;
const ID_TRACK_BLOCK_ADDITION_MAPPING: u32 = 0x41E4;
const ID_BLK_ADD_ID_VALUE: u32 = 0x41F0;
const ID_BLK_ADD_ID_NAME: u32 = 0x41A4;
const ID_BLK_ADD_ID_TYPE: u32 = 0x41E7;
const ID_BLK_ADD_ID_EXTRADATA: u32 = 0x41ED;

// Video
const ID_VIDEO: u32 = 0xE0;
const ID_VIDEO_FRAME_RATE: u32 = 0x2383E3;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_PIXEL_CROP_B: u32 = 0x54AA;
const ID_PIXEL_CROP_T: u32 = 0x54BB;
const ID_PIXEL_CROP_L: u32 = 0x54CC;
const ID_PIXEL_CROP_R: u32 = 0x54DD;
const ID_DISPLAY_WIDTH: u32 = 0x54B0;
const ID_DISPLAY_HEIGHT: u32 = 0x54BA;
const ID_DISPLAY_UNIT: u32 = 0x54B2;
const ID_VIDEO_FLAG_INTERLACED: u32 = 0x9A;
const ID_VIDEO_FIELD_ORDER: u32 = 0x9D;
const ID_VIDEO_STEREO_MODE: u32 = 0x53B8;
const ID_VIDEO_ALPHA_MODE: u32 = 0x53C0;
const ID_VIDEO_COLOR_SPACE: u32 = 0x2EB524;
const ID_VIDEO_COLOR: u32 = 0x55B0;
const ID_VIDEO_COLOR_MATRIX_COEFF: u32 = 0x55B1;
const ID_VIDEO_COLOR_BITS_PER_CHANNEL: u32 = 0x55B2;
const ID_VIDEO_COLOR_CHROMA_SUB_HORZ: u32 = 0x55B3;
const ID_VIDEO_COLOR_CHROMA_SUB_VERT: u32 = 0x55B4;
const ID_VIDEO_COLOR_CB_SUB_HORZ: u32 = 0x55B5;
const ID_VIDEO_COLOR_CB_SUB_VERT: u32 = 0x55B6;
const ID_VIDEO_COLOR_CHROMA_SITING_HORZ: u32 = 0x55B7;
const ID_VIDEO_COLOR_CHROMA_SITING_VERT: u32 = 0x55B8;
const ID_VIDEO_COLOR_RANGE: u32 = 0x55B9;
const ID_VIDEO_COLOR_TRANSFER: u32 = 0x55BA;
const ID_VIDEO_COLOR_PRIMARIES: u32 = 0x55BB;
const ID_VIDEO_COLOR_MAX_CLL: u32 = 0x55BC;
const ID_VIDEO_COLOR_MAX_FALL: u32 = 0x55BD;
const ID_VIDEO_COLOR_MASTERING_META: u32 = 0x55D0;
const ID_VIDEO_COLOR_RX: u32 = 0x55D1;
const ID_VIDEO_COLOR_RY: u32 = 0x55D2;
const ID_VIDEO_COLOR_GX: u32 = 0x55D3;
const ID_VIDEO_COLOR_GY: u32 = 0x55D4;
const ID_VIDEO_COLOR_BX: u32 = 0x55D5;
const ID_VIDEO_COLOR_BY: u32 = 0x55D6;
const ID_VIDEO_COLOR_WHITE_X: u32 = 0x55D7;
const ID_VIDEO_COLOR_WHITE_Y: u32 = 0x55D8;
const ID_VIDEO_COLOR_LUMINANCE_MAX: u32 = 0x55D9;
const ID_VIDEO_COLOR_LUMINANCE_MIN: u32 = 0x55DA;
const ID_VIDEO_PROJECTION: u32 = 0x7670;

// Audio
const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQ: u32 = 0xB5;
const ID_OUT_SAMPLING_FREQ: u32 = 0x78B5;
const ID_CHANNELS: u32 = 0x9F;
const ID_BIT_DEPTH: u32 = 0x6264;

// Content encodings
const ID_TRACK_CONTENT_ENCODINGS: u32 = 0x6D80;
const ID_TRACK_CONTENT_ENCODING: u32 = 0x6240;
const ID_ENCODING_SCOPE: u32 = 0x5032;
const ID_ENCODING_TYPE: u32 = 0x5033;
const ID_ENCODING_COMPRESSION: u32 = 0x5034;
const ID_ENCODING_COMP_ALGO: u32 = 0x4254;
const ID_ENCODING_COMP_SETTINGS: u32 = 0x4255;
const ID_ENCODING_ENCRYPTION: u32 = 0x5035;
const ID_ENCODING_ENC_KEY_ID: u32 = 0x47E2;
const ID_ENCODING_ENC_ALGO: u32 = 0x47E1;

/// `MatroskaTrackEncodingCompAlgo` (matroska.h).
pub const MATROSKA_TRACK_ENCODING_COMP_ZLIB: u64 = 0;
pub const MATROSKA_TRACK_ENCODING_COMP_BZLIB: u64 = 1;
pub const MATROSKA_TRACK_ENCODING_COMP_LZO: u64 = 2;
pub const MATROSKA_TRACK_ENCODING_COMP_HEADERSTRIP: u64 = 3;

/// `MatroskaBlockAddIDType` (matroska.h).
pub const MATROSKA_BLOCK_ADD_ID_TYPE_DEFAULT: u64 = 0;
pub const MATROSKA_BLOCK_ADD_ID_TYPE_OPAQUE: u64 = 1;
pub const MATROSKA_BLOCK_ADD_ID_TYPE_ITU_T_T35: u64 = 4;

/// `AVPacketSideData` types used by the demuxer (libavcodec/packet.h enum
/// order: PALETTE = 0 ... SKIP_SAMPLES = 11, MATROSKA_BLOCKADDITIONAL = 15,
/// WEBVTT_IDENTIFIER = 16, WEBVTT_SETTINGS = 17).
pub const AV_PKT_DATA_PALETTE: i32 = 0;
pub const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;
pub const AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL: i32 = 15;
pub const AV_PKT_DATA_WEBVTT_IDENTIFIER: i32 = 16;
pub const AV_PKT_DATA_WEBVTT_SETTINGS: i32 = 17;

// Clusters / blocks
const ID_CLUSTER_TIMECODE: u32 = 0xE7;
const ID_CLUSTER_POSITION: u32 = 0xA7;
const ID_CLUSTER_PREV_SIZE: u32 = 0xAB;
const ID_SIMPLEBLOCK: u32 = 0xA3;
const ID_BLOCKGROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_ADDITIONS: u32 = 0x75A1;
const ID_BLOCK_MORE: u32 = 0xA6;
const ID_BLOCK_ADD_ID: u32 = 0xEE;
const ID_BLOCK_ADDITIONAL: u32 = 0xA5;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_BLOCK_REFERENCE: u32 = 0xFB;
const ID_DISCARD_PADDING: u32 = 0x75A2;

// Cues / SeekHead
const ID_SEEK_ENTRY: u32 = 0x4DBB;
const ID_SEEK_ID: u32 = 0x53AB;
const ID_SEEK_POSITION: u32 = 0x53AC;
const ID_POINT_ENTRY: u32 = 0xBB;
const ID_CUE_TIME: u32 = 0xB3;
const ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const ID_CUE_TRACK: u32 = 0xF7;
const ID_CUE_CLUSTER_POSITION: u32 = 0xF1;

// Chapters (matroskadec.c matroska_chapters / matroska_chapter /
// matroska_chapter_entry / matroska_chapter_display).
const ID_EDITION_ENTRY: u32 = 0x45B9;
const ID_CHAPTER_ATOM: u32 = 0xB6;
const ID_CHAPTER_UID: u32 = 0x73C4;
const ID_CHAPTER_TIME_START: u32 = 0x91;
const ID_CHAPTER_TIME_END: u32 = 0x92;
const ID_CHAPTER_DISPLAY: u32 = 0x80;
const ID_CHAP_STRING: u32 = 0x85;

/// `MatroskaTrackVideoColor` plus the nested mastering metadata
/// (`MatroskaMasteringMeta`).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoColor {
    pub matrix_coefficients: u64,
    pub bits_per_channel: u64,
    pub chroma_sub_horz: u64,
    pub chroma_sub_vert: u64,
    pub cb_sub_horz: u64,
    pub cb_sub_vert: u64,
    pub chroma_siting_horz: u64,
    pub chroma_siting_vert: u64,
    pub range: u64,
    pub transfer_characteristics: u64,
    pub primaries: u64,
    pub max_cll: u64,
    pub max_fall: u64,
    pub mastering: MasteringMeta,
}

impl Default for VideoColor {
    fn default() -> Self {
        Self {
            matrix_coefficients: rustmpeg_codec_core::codec_par::color::SPC_UNSPECIFIED as u64,
            bits_per_channel: 0,
            chroma_sub_horz: 0,
            chroma_sub_vert: 0,
            cb_sub_horz: 0,
            cb_sub_vert: 0,
            chroma_siting_horz: 0,
            chroma_siting_vert: 0,
            range: rustmpeg_codec_core::codec_par::color::RANGE_UNSPECIFIED as u64,
            transfer_characteristics: rustmpeg_codec_core::codec_par::color::TRC_UNSPECIFIED as u64,
            primaries: rustmpeg_codec_core::codec_par::color::PRIM_UNSPECIFIED as u64,
            max_cll: 0,
            max_fall: 0,
            mastering: MasteringMeta::default(),
        }
    }
}

/// `MatroskaMasteringMeta`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MasteringMeta {
    pub r_x: f64,
    pub r_y: f64,
    pub g_x: f64,
    pub g_y: f64,
    pub b_x: f64,
    pub b_y: f64,
    pub white_x: f64,
    pub white_y: f64,
    pub min_luminance: f64,
    pub max_luminance: f64,
}

/// One `MatroskaTrackEncoding`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackEncoding {
    pub scope: u64,
    pub type_: u64,
    pub compression_algo: u64,
    pub compression_settings: Vec<u8>,
    pub encryption_algo: u64,
    pub encryption_key_id: Vec<u8>,
}

impl Default for TrackEncoding {
    fn default() -> Self {
        Self {
            // ebml_parse_nest() applies the syntax defaults.
            scope: 1,
            type_: 0,
            compression_algo: MATROSKA_TRACK_ENCODING_COMP_ZLIB,
            compression_settings: Vec::new(),
            encryption_algo: 0,
            encryption_key_id: Vec::new(),
        }
    }
}

/// One `MatroskaBlockAdditionMapping`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockAdditionMapping {
    pub value: u64,
    pub name: Option<String>,
    pub type_: u64,
    pub extradata: Vec<u8>,
}

/// One `MatroskaTrack` (matroskadec.c), plus the stream index assigned by
/// `matroska_parse_tracks()`.
#[derive(Debug, Clone)]
pub struct TrackState {
    pub track_number: i64,
    /// `MatroskaTrack.uid` (`TrackUID`, matched by tag targets).
    pub uid: u64,
    pub codec_id_str: String,
    pub codec_id: i32,
    pub track_type: i64,
    /// `MatroskaTrack.language` (`TrackLanguage`, default "eng").
    pub language: String,
    /// `MatroskaTrack.name` (`TrackName`).
    pub name: Option<String>,
    pub width: i32,
    pub height: i32,
    pub sample_rate: i32,
    /// `audio.out_samplerate` (`OutputSamplingFrequency`).
    pub out_sample_rate: i32,
    pub channels: i32,
    pub bit_depth: i32,
    pub default_duration_ns: i64,
    pub color_space_fourcc: [u8; 4],
    /// `video.color_space.size == 4` (the fourcc is written to codec_tag).
    pub has_color_space: bool,

    // ---- MatroskaTrack fields ported below ----
    /// `codec_priv` (`CodecPrivate`).
    pub codec_priv: Vec<u8>,
    /// `codec_delay` (ns).
    pub codec_delay: u64,
    /// `seek_preroll` (ns).
    pub seek_preroll: u64,
    /// `time_scale` (`TrackTimestampScale`, default 1.0).
    pub time_scale: f64,
    pub flag_comment: u64,
    pub flag_default: u64,
    pub flag_forced: u64,
    pub flag_hearing_impaired: u64,
    pub flag_visual_impaired: u64,
    pub flag_text_descriptions: u64,
    /// `flag_original` is a `CountedElement`: `None` when absent, otherwise
    /// the last value seen.
    pub flag_original: Option<u64>,
    /// `video.display_width` (default -1).
    pub display_width: i64,
    /// `video.display_height` (default -1).
    pub display_height: i64,
    /// `video.display_unit` (default PIXELS = 0).
    pub display_unit: u64,
    pub pixel_crop: [i64; 4], // l, r, t, b
    pub interlaced: u64,
    pub field_order: u64,
    pub stereo_mode: u64,
    pub alpha_mode: u64,
    pub frame_rate: f64,
    pub color: VideoColor,
    pub encodings: Vec<TrackEncoding>,
    pub max_block_additional_id: u64,
    pub block_addition_mappings: Vec<BlockAdditionMapping>,
    /// `MatroskaTrack.ms_compat` (VfW tracks use DTS).
    pub ms_compat: bool,
    /// `MatroskaTrack.needs_decoding` (content-encoding applied to blocks).
    pub needs_decoding: bool,
    /// `MatroskaTrack.end_timecode`, updated while demuxing blocks.
    pub end_timecode: u64,
    /// `MatroskaTrack.palette` (`AVPALETTE_COUNT` ARGB entries, filled by
    /// `ff_get_qtpalette()` for `V_QUICKTIME` tracks).
    pub palette: [u32; crate::qtpalette::AVPALETTE_COUNT],
    /// `MatroskaTrack.has_palette`: the palette is attached as
    /// `AV_PKT_DATA_PALETTE` side data to the next delivered packet.
    pub has_palette: bool,
    /// `MatroskaTrack.stream` index in `AVFormatContext.streams` (`None`
    /// when the track was skipped by `matroska_parse_tracks`).
    pub stream_index: Option<usize>,
    /// `codec_delay_in_track_tb`.
    pub codec_delay_in_track_tb: i64,
}

impl Default for TrackState {
    fn default() -> Self {
        Self {
            track_number: 0,
            uid: 0,
            codec_id_str: String::new(),
            codec_id: 0,
            track_type: 0,
            language: "eng".to_string(),
            name: None,
            width: 0,
            height: 0,
            sample_rate: 0,
            out_sample_rate: 0,
            channels: 0,
            bit_depth: 0,
            default_duration_ns: 0,
            color_space_fourcc: [0; 4],
            has_color_space: false,
            codec_priv: Vec::new(),
            codec_delay: 0,
            seek_preroll: 0,
            time_scale: 1.0,
            flag_comment: 0,
            flag_default: 1,
            flag_forced: 0,
            flag_hearing_impaired: 0,
            flag_visual_impaired: 0,
            flag_text_descriptions: 0,
            flag_original: None,
            display_width: -1,
            display_height: -1,
            display_unit: 0,
            pixel_crop: [0; 4],
            interlaced: 0,
            field_order: 2,
            stereo_mode: 15,
            alpha_mode: 0,
            frame_rate: 0.0,
            color: VideoColor::default(),
            encodings: Vec::new(),
            max_block_additional_id: 0,
            block_addition_mappings: Vec::new(),
            ms_compat: false,
            needs_decoding: false,
            end_timecode: 0,
            palette: [0; crate::qtpalette::AVPALETTE_COUNT],
            has_palette: false,
            stream_index: None,
            codec_delay_in_track_tb: 0,
        }
    }
}

/// One `MatroskaIndex` entry (a CuePoint): a timestamp and the
/// (track number, cluster position) pairs of its CueTrackPositions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CueEntry {
    /// `MatroskaIndex.time` in TimestampScale units.
    pub time: u64,
    pub positions: Vec<(u64, u64)>,
}

/// `CueDesc` (matroskadec.c `webm_dash_manifest` demuxer): the byte range
/// and timestamp range covered by one index entry. All fields are -1 on the
/// error sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CueDesc {
    pub start_time_ns: i64,
    pub end_time_ns: i64,
    pub start_offset: i64,
    pub end_offset: i64,
}

/// One `MatroskaChapter` (matroskadec.c): a ChapterAtom inside an
/// EditionEntry. `start`/`end` keep the C `uint64_t` fields together with
/// their `AV_NOPTS_VALUE` default; `title` is the last ChapterDisplay's
/// ChapString (the C field is overwritten by every parsed display).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChapterEntry {
    pub start: u64,
    pub end: u64,
    pub uid: u64,
    pub title: Option<String>,
}

/// Matroska demuxer state (`MatroskaDemuxContext` fields that are ported).
#[derive(Debug)]
pub struct MatroskaDemuxer {
    /// `MatroskaDemuxContext.time_scale` (`TimestampScale`, default 1e6).
    pub timestamp_scale_ns: i64,
    pub tracks: Vec<TrackState>,
    /// Parsed `MatroskaChapter` list (`MatroskaDemuxContext.chapters`).
    pub chapters: Vec<ChapterEntry>,
    /// Parsed `MatroskaTags` list (`MatroskaDemuxContext.tags`).
    pub tags: Vec<MatroskaTags>,
    /// Parsed `MatroskaAttachment` list (`MatroskaDemuxContext.attachments`).
    pub attachments: Vec<MatroskaAttachment>,
    /// `(FileUID, AVStream index)` of the attachment streams created by
    /// `matroska_read_header()`; `matroska_convert_tags()` resolves
    /// attachment-targeted tags through it.
    attachment_streams: Vec<(u64, usize)>,
    /// `MatroskaDemuxContext.title` (Info Title).
    pub title: Option<String>,
    /// `MatroskaDemuxContext.muxingapp` (Info MuxingApp).
    pub muxingapp: Option<String>,
    /// `MatroskaDemuxContext.date_utc` (Info DateUTC binary payload).
    pub date_utc: Vec<u8>,
    /// `MatroskaDemuxContext.duration` (timecode units, as a double).
    pub duration: f64,
    /// `MatroskaDemuxContext.is_webm`.
    pub is_webm: bool,
    /// `MatroskaDemuxContext.index`: parsed CuePoints.
    pub cues: Vec<CueEntry>,
    /// Offset of the Segment element (SeekPosition/CueClusterPosition base).
    pub segment_start: usize,
    /// SeekHead entries `(element id, segment-relative position)` from the
    /// last `read_header()`, used by the `webm_dash_manifest` demuxer mode.
    pub seekhead: Vec<(u32, u64)>,
    /// Absolute offset of the first Cluster element id, used by the
    /// `webm_dash_manifest` demuxer mode to compute the initialization range.
    pub first_cluster_pos: Option<usize>,
    /// `FormatContextInternal.chapter_ids_monotonic`, used by the
    /// `avpriv_new_chapter()` emulation when chapters are materialized.
    chapter_ids_monotonic: bool,
    cluster_timecode: u64,
    pending: std::collections::VecDeque<AVPacket>,
    data: Vec<u8>,
    /// Current linear parse position in [`Self::data`].
    pos: usize,
    /// `MatroskaDemuxContext.skip_to_keyframe` / `skip_to_timecode`.
    skip_to_keyframe: bool,
    skip_to_timecode: i64,
    /// `matroska_resync()` requested (byte seek or a broken element).
    resync: bool,
    done: bool,
}

impl Default for MatroskaDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MatroskaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            timestamp_scale_ns: 1_000_000,
            tracks: Vec::new(),
            chapters: Vec::new(),
            tags: Vec::new(),
            attachments: Vec::new(),
            attachment_streams: Vec::new(),
            title: None,
            muxingapp: None,
            date_utc: Vec::new(),
            duration: 0.0,
            is_webm: false,
            cues: Vec::new(),
            segment_start: 0,
            seekhead: Vec::new(),
            first_cluster_pos: None,
            chapter_ids_monotonic: false,
            cluster_timecode: 0,
            pending: std::collections::VecDeque::new(),
            data: Vec::new(),
            pos: 0,
            skip_to_keyframe: false,
            skip_to_timecode: 0,
            resync: false,
            done: false,
        }
    }

    /// `matroska_probe`.
    pub fn probe_bytes(data: &[u8]) -> i32 {
        // `matroska_doctypes`.
        const DOCTYPES: [&[u8]; 2] = [b"matroska", b"webm"];
        if data.len() < 5 {
            return 0;
        }
        if u32::from_be_bytes(data[0..4].try_into().unwrap()) != ID_EBML_HEADER {
            return 0;
        }
        // Length of the EBML header: leading-bit counted, value bits only.
        let mut len_mask: u32 = 0x80;
        let mut size = 1usize;
        let mut total: u64 = u64::from(data[4]);
        while size <= 8 && total & u64::from(len_mask) == 0 {
            size += 1;
            len_mask >>= 1;
        }
        if size > 8 {
            return 0;
        }
        total &= u64::from(len_mask - 1);
        let mut n = 1usize;
        while n < size {
            if 4 + n >= data.len() {
                return 0;
            }
            total = (total << 8) | u64::from(data[4 + n]);
            n += 1;
        }
        if total + 1 == 1u64 << (7 * size) {
            // Unknown-length header - simply parse the whole buffer.
            total = (data.len() as u64).saturating_sub(4 + size as u64);
        } else if (data.len() as u64) < 4 + size as u64 + total {
            // The probe data does not contain the whole header.
            return 0;
        }
        // The header should contain a known document type. Like upstream we
        // do not parse the header but look for the doctype string inside it.
        for doctype in DOCTYPES {
            let probelen = doctype.len() as u64;
            if total < probelen {
                continue;
            }
            let start = 4 + size;
            let last = start + (total - probelen) as usize;
            for n in start..=last {
                if n + doctype.len() <= data.len() && &data[n..n + doctype.len()] == doctype {
                    return AVPROBE_SCORE_MAX;
                }
            }
        }
        // Probably a valid EBML header but no recognised doctype.
        AVPROBE_SCORE_EXTENSION
    }

    fn read_all(io: &mut dyn AvioRead) -> Result<Vec<u8>, i32> {
        let mut out = Vec::new();
        let mut buf = [0u8; 16384];
        loop {
            let n = io.avio_read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        Ok(out)
    }

    fn elem(data: &[u8], pos: usize) -> Result<(u32, i64, usize, usize), i32> {
        // returns (id, size, header_len, data_start)
        let (id, idn) = read_id(data, pos)?;
        let (size, szn) = read_size(data, pos + idn)?;
        Ok((id, size, idn + szn, pos + idn + szn))
    }

    fn master_end(size: i64, data_start: usize, limit: usize) -> usize {
        if size < 0 {
            limit
        } else {
            (data_start + size as usize).min(limit)
        }
    }

    /// [`Self::master_end`] clamped so that a malformed child whose header
    /// runs past its parent never yields a reversed slice range.
    fn child_end(size: i64, data_start: usize, limit: usize) -> usize {
        Self::master_end(size, data_start, limit).max(data_start)
    }

    /// `ebml_read_num()`: an EBML variable-length number with the marker bit
    /// masked off. `max_size` bounds the encoded length (1..=8).
    fn ebml_num(data: &[u8], pos: usize, max_size: usize) -> Result<(u64, usize), i32> {
        if pos >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let first = data[pos];
        if first == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let len = first.leading_zeros() as usize + 1;
        if len > max_size || pos + len > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut total = (first as u64) ^ (1u64 << (8 - len));
        for &b in &data[pos + 1..pos + len] {
            total = (total << 8) | b as u64;
        }
        Ok((total, len))
    }

    /// `matroska_ebmlnum_sint()`: the "weird" signed EBML number used by
    /// EBML lacing (BlockReference and DiscardPadding are plain EBML_SINT
    /// payloads, read by [`Self::sint`]).
    fn ebml_sint(data: &[u8], pos: usize) -> Result<(i64, usize), i32> {
        let (unum, res) = Self::ebml_num(data, pos, 8)?;
        Ok((
            unum as i64 - ((1i64 << (7 * res - 1)) - 1),
            res,
        ))
    }

    /// Payload of a child element, clamped to the buffer.
    fn payload<'a>(data: &'a [u8], ds: usize, elem_end: usize) -> &'a [u8] {
        let end = elem_end.min(data.len());
        if ds >= end {
            &[]
        } else {
            &data[ds..end]
        }
    }

    /// `ebml_read_uint()` over an in-memory payload (size 0 = default).
    fn uint(data: &[u8], ds: usize, elem_end: usize, default: u64) -> u64 {
        let p = Self::payload(data, ds, elem_end);
        if p.is_empty() {
            return default;
        }
        let mut v = 0u64;
        for &b in p {
            v = (v << 8) | u64::from(b);
        }
        v
    }

    /// `ebml_read_sint()` over an in-memory payload (size 0 = default).
    fn sint(data: &[u8], ds: usize, elem_end: usize, default: i64) -> i64 {
        let p = Self::payload(data, ds, elem_end);
        if p.is_empty() {
            return default;
        }
        let mut v = i64::from(p[0] as i8);
        for &b in &p[1..] {
            v = ((v as u64) << 8 | u64::from(b)) as i64;
        }
        v
    }

    /// `ebml_read_float()` over an in-memory payload (0 = default,
    /// 4 = f32, 8 = f64; anything else is invalid and keeps the default).
    fn float(data: &[u8], ds: usize, elem_end: usize, default: f64) -> f64 {
        let p = Self::payload(data, ds, elem_end);
        match p.len() {
            0 => default,
            4 => f64::from(f32::from_bits(u32::from_be_bytes(p.try_into().unwrap()))),
            8 => f64::from_bits(u64::from_be_bytes(p.try_into().unwrap())),
            _ => default,
        }
    }

    fn parse_info(&mut self, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_TIMESTAMP_SCALE => {
                    self.timestamp_scale_ns =
                        Self::uint(data, ds, elem_end, 1_000_000) as i64;
                }
                ID_DURATION => {
                    // EBML_FLOAT: 0/4/8 byte payloads, invalid sizes are
                    // rejected by upstream (we keep the default there).
                    if matches!(size, 0 | 4 | 8) {
                        self.duration = Self::float(data, ds, elem_end, 0.0);
                    }
                }
                ID_TITLE => self.title = Some(ebml_utf8(Self::payload(data, ds, elem_end))),
                ID_MUXINGAPP => {
                    self.muxingapp = Some(ebml_utf8(Self::payload(data, ds, elem_end)));
                }
                ID_WRITINGAPP | ID_SEGMENT_UID => {} // EBML_NONE
                ID_DATEUTC => self.date_utc = Self::payload(data, ds, elem_end).to_vec(),
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    fn parse_tracks(&mut self, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            if id == ID_TRACK_ENTRY {
                self.parse_track_entry(data, ds, elem_end);
            }
            p = elem_end;
            if size < 0 { break; }
        }
    }

    /// `matroska_track` (`TrackEntry`): every field of the upstream syntax,
    /// with the `ebml_parse_nest()` defaults carried by
    /// [`TrackState::default`]. Codec-specific interpretation happens in
    /// `matroska_parse_tracks()` ([`Self::build_streams`]).
    fn parse_track_entry(&mut self, data: &[u8], mut p: usize, end: usize) {
        let mut tr = TrackState::default();
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_TRACK_NUMBER => tr.track_number = Self::uint(data, ds, elem_end, 0) as i64,
                ID_TRACK_UID => tr.uid = Self::uint(data, ds, elem_end, 0),
                ID_TRACK_TYPE => tr.track_type = Self::uint(data, ds, elem_end, 0) as i64,
                ID_CODECID => {
                    // EBML_STR: a zero-size element leaves the pointer NULL.
                    if size != 0 {
                        tr.codec_id_str = ebml_utf8(Self::payload(data, ds, elem_end));
                    }
                }
                ID_CODEC_PRIVATE => {
                    tr.codec_priv = Self::payload(data, ds, elem_end).to_vec();
                }
                ID_CODEC_DELAY => tr.codec_delay = Self::uint(data, ds, elem_end, 0),
                ID_SEEK_PREROLL => tr.seek_preroll = Self::uint(data, ds, elem_end, 0),
                ID_TRACK_LANGUAGE => {
                    tr.language = if size == 0 {
                        "eng".to_string()
                    } else {
                        ebml_utf8(Self::payload(data, ds, elem_end))
                    };
                }
                ID_TRACK_NAME => {
                    if size != 0 {
                        tr.name = Some(ebml_utf8(Self::payload(data, ds, elem_end)));
                    }
                }
                ID_TRACK_DEFAULT_DURATION => {
                    tr.default_duration_ns = Self::uint(data, ds, elem_end, 0) as i64;
                }
                ID_TRACK_TIMECODE_SCALE => {
                    tr.time_scale = Self::float(data, ds, elem_end, 1.0);
                }
                ID_TRACK_FLAG_COMMENTARY => {
                    tr.flag_comment = Self::uint(data, ds, elem_end, 0);
                }
                ID_TRACK_FLAG_DEFAULT => {
                    tr.flag_default = Self::uint(data, ds, elem_end, 1);
                }
                ID_TRACK_FLAG_FORCED => tr.flag_forced = Self::uint(data, ds, elem_end, 0),
                ID_TRACK_FLAG_HEARING_IMPAIRED => {
                    tr.flag_hearing_impaired = Self::uint(data, ds, elem_end, 0);
                }
                ID_TRACK_FLAG_VISUAL_IMPAIRED => {
                    tr.flag_visual_impaired = Self::uint(data, ds, elem_end, 0);
                }
                ID_TRACK_FLAG_TEXT_DESCRIPTIONS => {
                    tr.flag_text_descriptions = Self::uint(data, ds, elem_end, 0);
                }
                // CountedElement: present when seen at least once, last wins.
                ID_TRACK_FLAG_ORIGINAL => {
                    tr.flag_original = Some(Self::uint(data, ds, elem_end, 0));
                }
                ID_VIDEO => Self::parse_track_video(&mut tr, data, ds, elem_end),
                ID_AUDIO => Self::parse_track_audio(&mut tr, data, ds, elem_end),
                ID_TRACK_CONTENT_ENCODINGS => {
                    Self::parse_track_encodings(&mut tr, data, ds, elem_end);
                }
                ID_TRACK_MAX_BLOCK_ADDITION_ID => {
                    tr.max_block_additional_id = Self::uint(data, ds, elem_end, 0);
                }
                ID_TRACK_BLOCK_ADDITION_MAPPING => tr
                    .block_addition_mappings
                    .push(Self::parse_block_addition_mapping(data, ds, elem_end)),
                // EBML_NONE: CodecName, CodecDecodeAll, CodecInfoURL,
                // CodecDownloadURL, TrackMinCache, TrackMaxCache,
                // TrackFlagEnabled, TrackFlagLacing, TrackOperation, ...
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        self.tracks.push(tr);
    }

    /// `matroska_track_video`.
    fn parse_track_video(tr: &mut TrackState, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_VIDEO_FRAME_RATE => tr.frame_rate = Self::float(data, ds, elem_end, 0.0),
                ID_DISPLAY_WIDTH => {
                    tr.display_width = Self::uint(data, ds, elem_end, u64::MAX) as i64;
                }
                ID_DISPLAY_HEIGHT => {
                    tr.display_height = Self::uint(data, ds, elem_end, u64::MAX) as i64;
                }
                ID_PIXEL_WIDTH => tr.width = Self::uint(data, ds, elem_end, 0) as i32,
                ID_PIXEL_HEIGHT => tr.height = Self::uint(data, ds, elem_end, 0) as i32,
                ID_VIDEO_COLOR_SPACE => {
                    let pl = Self::payload(data, ds, elem_end);
                    if pl.len() >= 4 {
                        tr.color_space_fourcc.copy_from_slice(&pl[..4]);
                    }
                    tr.has_color_space = pl.len() == 4;
                }
                ID_VIDEO_ALPHA_MODE => tr.alpha_mode = Self::uint(data, ds, elem_end, 0),
                ID_VIDEO_COLOR => Self::parse_video_color(&mut tr.color, data, ds, elem_end),
                // Projection exports coded side data (display matrix /
                // spherical), which the local AVStream cannot carry.
                ID_VIDEO_PROJECTION => {}
                ID_PIXEL_CROP_B => tr.pixel_crop[3] = Self::uint(data, ds, elem_end, 0) as i64,
                ID_PIXEL_CROP_T => tr.pixel_crop[2] = Self::uint(data, ds, elem_end, 0) as i64,
                ID_PIXEL_CROP_L => tr.pixel_crop[0] = Self::uint(data, ds, elem_end, 0) as i64,
                ID_PIXEL_CROP_R => tr.pixel_crop[1] = Self::uint(data, ds, elem_end, 0) as i64,
                ID_DISPLAY_UNIT => tr.display_unit = Self::uint(data, ds, elem_end, 0),
                ID_VIDEO_FLAG_INTERLACED => tr.interlaced = Self::uint(data, ds, elem_end, 0),
                ID_VIDEO_FIELD_ORDER => tr.field_order = Self::uint(data, ds, elem_end, 2),
                ID_VIDEO_STEREO_MODE => tr.stereo_mode = Self::uint(data, ds, elem_end, 15),
                _ => {} // VideoAspectRatio is EBML_NONE
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_track_audio`.
    fn parse_track_audio(tr: &mut TrackState, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_SAMPLING_FREQ => {
                    tr.sample_rate = Self::float(data, ds, elem_end, 8000.0) as i32;
                }
                ID_OUT_SAMPLING_FREQ => {
                    tr.out_sample_rate = Self::float(data, ds, elem_end, 0.0) as i32;
                }
                ID_BIT_DEPTH => tr.bit_depth = Self::uint(data, ds, elem_end, 0) as i32,
                ID_CHANNELS => tr.channels = Self::uint(data, ds, elem_end, 1) as i32,
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_track_video_color` + `matroska_mastering_meta`.
    fn parse_video_color(color: &mut VideoColor, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_VIDEO_COLOR_MATRIX_COEFF => {
                    color.matrix_coefficients = Self::uint(data, ds, elem_end, 2);
                }
                ID_VIDEO_COLOR_BITS_PER_CHANNEL => {
                    color.bits_per_channel = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_CHROMA_SUB_HORZ => {
                    color.chroma_sub_horz = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_CHROMA_SUB_VERT => {
                    color.chroma_sub_vert = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_CB_SUB_HORZ => {
                    color.cb_sub_horz = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_CB_SUB_VERT => {
                    color.cb_sub_vert = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_CHROMA_SITING_HORZ => {
                    color.chroma_siting_horz = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_CHROMA_SITING_VERT => {
                    color.chroma_siting_vert = Self::uint(data, ds, elem_end, 0);
                }
                ID_VIDEO_COLOR_RANGE => color.range = Self::uint(data, ds, elem_end, 0),
                ID_VIDEO_COLOR_TRANSFER => {
                    color.transfer_characteristics = Self::uint(data, ds, elem_end, 2);
                }
                ID_VIDEO_COLOR_PRIMARIES => {
                    color.primaries = Self::uint(data, ds, elem_end, 2);
                }
                ID_VIDEO_COLOR_MAX_CLL => color.max_cll = Self::uint(data, ds, elem_end, 0),
                ID_VIDEO_COLOR_MAX_FALL => color.max_fall = Self::uint(data, ds, elem_end, 0),
                ID_VIDEO_COLOR_MASTERING_META => {
                    Self::parse_mastering_meta(&mut color.mastering, data, ds, elem_end);
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_mastering_meta` (`MasteringMetadata`).
    fn parse_mastering_meta(meta: &mut MasteringMeta, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            let v = Self::float(data, ds, elem_end, 0.0);
            match id {
                ID_VIDEO_COLOR_RX => meta.r_x = v,
                ID_VIDEO_COLOR_RY => meta.r_y = v,
                ID_VIDEO_COLOR_GX => meta.g_x = v,
                ID_VIDEO_COLOR_GY => meta.g_y = v,
                ID_VIDEO_COLOR_BX => meta.b_x = v,
                ID_VIDEO_COLOR_BY => meta.b_y = v,
                ID_VIDEO_COLOR_WHITE_X => meta.white_x = v,
                ID_VIDEO_COLOR_WHITE_Y => meta.white_y = v,
                // LuminanceMin has a syntax default of 1.
                ID_VIDEO_COLOR_LUMINANCE_MIN => {
                    meta.min_luminance = Self::float(data, ds, elem_end, 1.0);
                }
                ID_VIDEO_COLOR_LUMINANCE_MAX => meta.max_luminance = v,
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_track_encodings` / `matroska_track_encoding` /
    /// `..._compression` / `..._encryption`.
    fn parse_track_encodings(tr: &mut TrackState, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            if id == ID_TRACK_CONTENT_ENCODING {
                let mut enc = TrackEncoding::default();
                let mut q = ds;
                while q < elem_end {
                    let (eid, esz, _ehl, eds) = match Self::elem(data, q) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let eend = Self::master_end(esz, eds, elem_end);
                    match eid {
                        ID_ENCODING_SCOPE => enc.scope = Self::uint(data, eds, eend, 1),
                        ID_ENCODING_TYPE => enc.type_ = Self::uint(data, eds, eend, 0),
                        ID_ENCODING_COMPRESSION => {
                            let mut r = eds;
                            while r < eend {
                                let (cid, csz, _chl, cds) = match Self::elem(data, r) {
                                    Ok(v) => v,
                                    Err(_) => break,
                                };
                                let cend = Self::master_end(csz, cds, eend);
                                match cid {
                                    ID_ENCODING_COMP_ALGO => {
                                        enc.compression_algo =
                                            Self::uint(data, cds, cend, MATROSKA_TRACK_ENCODING_COMP_ZLIB);
                                    }
                                    ID_ENCODING_COMP_SETTINGS => {
                                        enc.compression_settings =
                                            Self::payload(data, cds, cend).to_vec();
                                    }
                                    _ => {}
                                }
                                r = cend;
                                if csz < 0 {
                                    break;
                                }
                            }
                        }
                        ID_ENCODING_ENCRYPTION => {
                            let mut r = eds;
                            while r < eend {
                                let (cid, csz, _chl, cds) = match Self::elem(data, r) {
                                    Ok(v) => v,
                                    Err(_) => break,
                                };
                                let cend = Self::master_end(csz, cds, eend);
                                match cid {
                                    ID_ENCODING_ENC_ALGO => {
                                        enc.encryption_algo = Self::uint(data, cds, cend, 0);
                                    }
                                    ID_ENCODING_ENC_KEY_ID => {
                                        enc.encryption_key_id =
                                            Self::payload(data, cds, cend).to_vec();
                                    }
                                    _ => {}
                                }
                                r = cend;
                                if csz < 0 {
                                    break;
                                }
                            }
                        }
                        _ => {} // ContentEncodingOrder is EBML_NONE
                    }
                    q = eend;
                    if esz < 0 {
                        break;
                    }
                }
                tr.encodings.push(enc);
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_block_addition_mapping`.
    fn parse_block_addition_mapping(
        data: &[u8],
        mut p: usize,
        end: usize,
    ) -> BlockAdditionMapping {
        let mut m = BlockAdditionMapping::default();
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_BLK_ADD_ID_VALUE => m.value = Self::uint(data, ds, elem_end, 0),
                ID_BLK_ADD_ID_NAME => {
                    m.name = Some(ebml_utf8(Self::payload(data, ds, elem_end)));
                }
                ID_BLK_ADD_ID_TYPE => m.type_ = Self::uint(data, ds, elem_end, 0),
                ID_BLK_ADD_ID_EXTRADATA => {
                    m.extradata = Self::payload(data, ds, elem_end).to_vec();
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        m
    }

    /// `matroska_chapters`: an EditionEntry list. Only EditionEntry's
    /// ChapterAtom children are parsed; EditionUID and the edition flags are
    /// EBML_NONE upstream.
    fn parse_chapters(&mut self, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            if id == ID_EDITION_ENTRY {
                let mut q = ds;
                while q < elem_end {
                    let (eid, esz, _ehl, eds) = match Self::elem(data, q) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let child_end = Self::master_end(esz, eds, elem_end);
                    if eid == ID_CHAPTER_ATOM {
                        self.parse_chapter_atom(data, eds, child_end);
                    }
                    q = child_end;
                    if esz < 0 {
                        break;
                    }
                }
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_chapter_entry`: one ChapterAtom. A nested ChapterAtom is
    /// EBML_NONE upstream, so it is skipped, not recursed into.
    fn parse_chapter_atom(&mut self, data: &[u8], mut p: usize, end: usize) {
        let mut ch = ChapterEntry {
            start: AV_NOPTS_VALUE as u64,
            end: AV_NOPTS_VALUE as u64,
            uid: 0,
            title: None,
        };
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            let payload = if size > 0 && ds + size as usize <= data.len() {
                &data[ds..ds + size as usize]
            } else if size < 0 {
                &data[ds..elem_end]
            } else {
                &[][..]
            };
            match id {
                ID_CHAPTER_TIME_START => ch.start = read_uint(payload),
                ID_CHAPTER_TIME_END => ch.end = read_uint(payload),
                ID_CHAPTER_UID => ch.uid = read_uint(payload),
                ID_CHAPTER_DISPLAY => {
                    if let Some(t) = Self::parse_chapter_display(data, ds, elem_end) {
                        ch.title = Some(t);
                    }
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        self.chapters.push(ch);
    }

    /// `matroska_chapter_display`: ChapString is EBML_UTF8, ChapLanguage and
    /// ChapCountry are EBML_NONE. Returns the last ChapString seen.
    fn parse_chapter_display(data: &[u8], mut p: usize, end: usize) -> Option<String> {
        let mut title = None;
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            if id == ID_CHAP_STRING {
                let plen = if size > 0 { size as usize } else { 0 };
                let stop = (ds + plen).min(data.len());
                title = Some(ebml_utf8(&data[ds..stop]));
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        title
    }

    /// matroska_read_header(): only chapters with a start, a nonzero uid
    /// and a strictly increasing start (or the very first start) become
    /// AVChapters.
    fn materialize_chapters(&mut self, ctx: &mut AVFormatContext) {
        let mut max_start: u64 = 0;
        for ch in &self.chapters {
            if ch.start != AV_NOPTS_VALUE as u64
                && ch.uid != 0
                && (max_start == 0 || ch.start > max_start)
            {
                add_chapter(
                    &mut ctx.chapters,
                    &mut self.chapter_ids_monotonic,
                    ch.uid as i64,
                    AVRational::new(1, 1_000_000_000),
                    ch.start as i64,
                    ch.end as i64,
                    ch.title.as_deref(),
                );
                max_start = ch.start;
            }
        }
    }

    /// `matroska_tags`: the Tag list. Each Tag owns a Targets element and a
    /// SimpleTag list; a second Targets element restarts from the defaults
    /// (upstream re-runs `ebml_parse_nest` on the same target struct).
    fn parse_tags(&mut self, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::child_end(size, ds, end);
            if id == crate::tags::ID_TAG {
                let mut t = MatroskaTags::default();
                let mut q = ds;
                while q < elem_end {
                    let (tid, tsz, _thl, tds) = match Self::elem(data, q) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let tend = Self::child_end(tsz, tds, elem_end);
                    match tid {
                        crate::tags::ID_SIMPLETAG => {
                            t.tag.push(Self::parse_simpletag(data, tds, tend));
                        }
                        crate::tags::ID_TAGTARGETS => {
                            t.target = Self::parse_tag_targets(data, tds, tend);
                        }
                        _ => {}
                    }
                    q = tend;
                    if tsz < 0 {
                        break;
                    }
                }
                self.tags.push(t);
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_attachments`/`matroska_attachment`: one
    /// [`MatroskaAttachment`] per `AttachedFile` with its `FileUID`,
    /// `FileName` (UTF-8), `FileMimeType` (ASCII), `FileData` (binary) and
    /// `FileDescription` (UTF-8).
    fn parse_attachments(&mut self, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::child_end(size, ds, end);
            if id == attachments::ID_ATTACHEDFILE {
                let mut a = MatroskaAttachment::default();
                let mut q = ds;
                while q < elem_end {
                    let (aid, asz, _ahl, ads) = match Self::elem(data, q) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let aend = Self::child_end(asz, ads, elem_end);
                    match aid {
                        attachments::ID_FILEUID => a.uid = read_uint(&data[ads..aend]),
                        attachments::ID_FILENAME => {
                            a.filename = Some(ebml_utf8(&data[ads..aend]));
                        }
                        attachments::ID_FILEMIMETYPE => {
                            a.mime = Some(ebml_utf8(&data[ads..aend]));
                        }
                        attachments::ID_FILEDATA => a.bin = data[ads..aend].to_vec(),
                        attachments::ID_FILEDESC => {
                            a.description = Some(ebml_utf8(&data[ads..aend]));
                        }
                        _ => {}
                    }
                    q = aend;
                    if asz < 0 {
                        break;
                    }
                }
                self.attachments.push(a);
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_simpletag`: TagName/TagString/TagLanguage/TagDefault (the
    /// spec-buggy `0x44B4` alias shares the `def` field) and nested
    /// SimpleTags. `lang` starts at the syntax default "und".
    fn parse_simpletag(data: &[u8], mut p: usize, end: usize) -> MatroskaTag {
        let mut tag = MatroskaTag::default();
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::child_end(size, ds, end);
            match id {
                crate::tags::ID_TAGNAME => tag.name = Some(ebml_utf8(&data[ds..elem_end])),
                crate::tags::ID_TAGSTRING => tag.string = Some(ebml_utf8(&data[ds..elem_end])),
                crate::tags::ID_TAGLANG => tag.lang = ebml_utf8(&data[ds..elem_end]),
                crate::tags::ID_TAGDEFAULT | crate::tags::ID_TAGDEFAULT_BUG => {
                    tag.def = read_uint(&data[ds..elem_end]);
                }
                crate::tags::ID_SIMPLETAG => {
                    tag.sub.push(Self::parse_simpletag(data, ds, elem_end));
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        tag
    }

    /// `matroska_tagtargets`: type string, type value (default 50) and the
    /// attachment/chapter/track UIDs.
    fn parse_tag_targets(data: &[u8], mut p: usize, end: usize) -> MatroskaTagTarget {
        let mut target = MatroskaTagTarget::default();
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::child_end(size, ds, end);
            match id {
                crate::tags::ID_TAGTARGETS_TYPE => {
                    target.type_ = Some(ebml_utf8(&data[ds..elem_end]));
                }
                crate::tags::ID_TAGTARGETS_TYPEVALUE => {
                    target.typevalue = read_uint(&data[ds..elem_end]);
                }
                crate::tags::ID_TAGTARGETS_TRACKUID => {
                    target.trackuid = read_uint(&data[ds..elem_end]);
                }
                crate::tags::ID_TAGTARGETS_CHAPTERUID => {
                    target.chapteruid = read_uint(&data[ds..elem_end]);
                }
                crate::tags::ID_TAGTARGETS_ATTACHUID => {
                    target.attachuid = read_uint(&data[ds..elem_end]);
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        target
    }

    /// `matroska_convert_tags()`: export every Tag into the metadata of its
    /// target (attachment stream, chapter, track, or the format itself).
    fn convert_tags(&mut self, ctx: &mut AVFormatContext) {
        for t in &self.tags {
            if t.target.attachuid != 0 {
                let uid = t.target.attachuid;
                for &(attach_uid, idx) in &self.attachment_streams {
                    if attach_uid != uid {
                        continue;
                    }
                    if let Some(st) = ctx.streams.get_mut(idx) {
                        let mut md = Metadata::List(&mut st.metadata);
                        convert_tag(&t.tag, &mut md, None);
                    }
                }
            } else if t.target.chapteruid != 0 {
                let uid = t.target.chapteruid;
                for ch in ctx.chapters.iter_mut().filter(|c| c.id as u64 == uid) {
                    let mut md = Metadata::List(&mut ch.metadata);
                    convert_tag(&t.tag, &mut md, None);
                }
            } else if t.target.trackuid != 0 {
                let uid = t.target.trackuid;
                // Every track whose UID matches (upstream loops over all of
                // them and updates each matching stream).
                for idx in 0..self.tracks.len() {
                    if self.tracks[idx].uid != uid {
                        continue;
                    }
                    let Some(si) = self.tracks[idx].stream_index else {
                        continue;
                    };
                    if let Some(st) = ctx.streams.get_mut(si) {
                        let mut md = Metadata::List(&mut st.metadata);
                        convert_tag(&t.tag, &mut md, None);
                    }
                }
            } else {
                let mut md = Metadata::Dict(&mut ctx.metadata);
                convert_tag(&t.tag, &mut md, t.target.type_.as_deref());
            }
        }
    }


}

/// EBML UTF-8 (matroskadec `ebml_read_ascii`): the raw payload is
/// NUL-terminated in C, so an embedded NUL ends the string for every
/// consumer (av_dict_set uses strlen).
fn ebml_utf8(payload: &[u8]) -> String {
    let end = payload.iter().position(|&b| b == 0).unwrap_or(payload.len());
    String::from_utf8_lossy(&payload[..end]).into_owned()
}

/// `av_dict_set(&meta, key, value, 0)` over the crate's
/// `Vec<(String, String)>` dictionary stand-in: a value overwrites the
/// first entry with that key, `None` removes it.
fn dict_set(meta: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    match value {
        Some(v) => {
            if let Some(e) = meta.iter_mut().find(|(k, _)| k == key) {
                e.1 = v.to_string();
            } else {
                meta.push((key.to_string(), v.to_string()));
            }
        }
        None => meta.retain(|(k, _)| k != key),
    }
}

/// `avpriv_new_chapter()` (libavformat/demux_utils.c) without the
/// `AVChapter` allocation: deduplicates by id while ids are monotonic and
/// always (re)sets id/time_base/start/end and the title metadata.
#[allow(clippy::too_many_arguments)]
fn add_chapter(
    chapters: &mut Vec<AVChapter>,
    chapter_ids_monotonic: &mut bool,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) {
    if end != AV_NOPTS_VALUE && start > end {
        return;
    }
    let mut existing: Option<usize> = None;
    if chapters.is_empty() {
        *chapter_ids_monotonic = true;
    } else if !*chapter_ids_monotonic || chapters[chapters.len() - 1].id >= id {
        existing = chapters.iter().position(|c| c.id == id);
        if existing.is_none() {
            *chapter_ids_monotonic = false;
        }
    }
    let idx = match existing {
        Some(i) => i,
        None => {
            chapters.push(AVChapter::default());
            chapters.len() - 1
        }
    };
    let chapter = &mut chapters[idx];
    dict_set(&mut chapter.metadata, "title", title);
    chapter.id = id;
    chapter.time_base = time_base;
    chapter.start = start;
    chapter.end = end;
}

fn stream_timebase(scale_ns: f64) -> AVRational {
    // avpriv_set_pts_info(stream, 64, time_scale * track_time_scale, 1e9)
    // reduces the time base with av_reduce.
    let (n, d, _) = rustmpeg_util::av_reduce(scale_ns as i64, 1_000_000_000, i32::MAX as i64);
    AVRational::new(n, d)
}


/// Per-stream fields produced by `matroska_parse_tracks()` before they are
/// applied to a fresh `AVStream`.
struct StreamSpec {
    codec_type: i32,
    codec_id: i32,
    codec_tag: u32,
    extradata: Option<Vec<u8>>,
    width: i32,
    height: i32,
    sample_rate: i32,
    channels: i32,
    /// Native channel mask recovered from FLAC's Vorbis comment (0 = none).
    ch_mask: u64,
    bits_per_coded_sample: i32,
    format: i32,
    profile: i32,
    block_align: i32,
    bit_rate: i64,
    initial_padding: i32,
    seek_preroll: i32,
    field_order: i32,
    color_range: i32,
    color_primaries: i32,
    color_trc: i32,
    color_space: i32,
    sample_aspect_ratio: AVRational,
    avg_frame_rate: AVRational,
    r_frame_rate: AVRational,
    disposition: i32,
    metadata: Vec<(String, String)>,
    time_base: AVRational,
}

impl Default for StreamSpec {
    fn default() -> Self {
        Self {
            codec_type: 0,
            codec_id: AV_CODEC_ID_NONE,
            codec_tag: 0,
            extradata: None,
            width: 0,
            height: 0,
            sample_rate: 0,
            channels: 0,
            ch_mask: 0,
            bits_per_coded_sample: 0,
            format: -1,
            profile: rustmpeg_codec_core::codec_par::AV_PROFILE_UNKNOWN,
            block_align: 0,
            bit_rate: 0,
            initial_padding: 0,
            seek_preroll: 0,
            field_order: field_order::UNKNOWN,
            color_range: 0,
            color_primaries: 0,
            color_trc: 0,
            color_space: 0,
            sample_aspect_ratio: AVRational::new(0, 1),
            avg_frame_rate: AVRational::new(0, 1),
            r_frame_rate: AVRational::new(0, 1),
            disposition: 0,
            metadata: Vec::new(),
            time_base: AVRational::new(0, 1),
        }
    }
}

/// `ff_matroska_video_stereo_mode` (libavformat/matroska.c).
pub const MATROSKA_VIDEO_STEREO_MODE: [&str; 15] = [
    "mono",
    "left_right",
    "bottom_top",
    "top_bottom",
    "checkerboard_rl",
    "checkerboard_lr",
    "row_interleaved_rl",
    "row_interleaved_lr",
    "col_interleaved_rl",
    "col_interleaved_lr",
    "anaglyph_cyan_red",
    "right_left",
    "anaglyph_green_magenta",
    "block_lr",
    "block_rl",
];

impl MatroskaDemuxer {
    /// `matroska_index` / `matroska_index_entry` / `matroska_index_pos`.
    fn parse_cues(cues: &mut Vec<CueEntry>, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            if id == ID_POINT_ENTRY {
                let mut cue = CueEntry::default();
                let mut q = ds;
                while q < elem_end {
                    let (cid, csz, _chl, cds) = match Self::elem(data, q) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let cend = Self::master_end(csz, cds, elem_end);
                    match cid {
                        ID_CUE_TIME => cue.time = Self::uint(data, cds, cend, 0),
                        ID_CUE_TRACK_POSITIONS => {
                            let mut track = 0u64;
                            let mut pos = 0u64;
                            let mut r = cds;
                            while r < cend {
                                let (pid, psz, _phl, pds) = match Self::elem(data, r) {
                                    Ok(v) => v,
                                    Err(_) => break,
                                };
                                let pend = Self::master_end(psz, pds, cend);
                                match pid {
                                    ID_CUE_TRACK => track = Self::uint(data, pds, pend, 0),
                                    ID_CUE_CLUSTER_POSITION => {
                                        pos = Self::uint(data, pds, pend, 0);
                                    }
                                    // CueRelativePosition, CueDuration and
                                    // CueBlockNumber are EBML_NONE.
                                    _ => {}
                                }
                                r = pend;
                                if psz < 0 {
                                    break;
                                }
                            }
                            cue.positions.push((track, pos));
                        }
                        _ => {}
                    }
                    q = cend;
                    if csz < 0 {
                        break;
                    }
                }
                cues.push(cue);
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_seekhead` / `matroska_seekhead_entry`: collect the
    /// (element id, segment-relative position) pairs.
    fn parse_seekhead(entries: &mut Vec<(u32, u64)>, data: &[u8], mut p: usize, end: usize) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            if id == ID_SEEK_ENTRY {
                let mut seek_id = 0u32;
                let mut seek_pos = u64::MAX;
                let mut q = ds;
                while q < elem_end {
                    let (sid, ssz, _shl, sds) = match Self::elem(data, q) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let send = Self::master_end(ssz, sds, elem_end);
                    match sid {
                        ID_SEEK_ID => seek_id = Self::uint(data, sds, send, 0) as u32,
                        ID_SEEK_POSITION => seek_pos = Self::uint(data, sds, send, u64::MAX),
                        _ => {}
                    }
                    q = send;
                    if ssz < 0 {
                        break;
                    }
                }
                entries.push((seek_id, seek_pos));
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
    }

    /// `matroska_parse_content_encodings()`: validate the encoding, apply it
    /// to CodecPrivate and decide whether block payloads need decoding.
    /// Returns the base64 encryption key id (metadata `enc_key_id`).
    fn parse_content_encodings(tr: &mut TrackState) -> Option<String> {
        if tr.encodings.len() > 1 {
            // "Multiple combined encodings not supported"
            return None;
        }
        let enc = tr.encodings.first()?.clone();
        let mut key_id = None;
        if enc.type_ != 0 {
            if !enc.encryption_key_id.is_empty() {
                key_id = Some(String::from_utf8_lossy(
                    &rustmpeg_util::av_base64_encode_to_vec(&enc.encryption_key_id),
                )
                .into_owned());
            } else {
                tr.encodings[0].scope = 0;
            }
        } else if !matches!(
            enc.compression_algo,
            MATROSKA_TRACK_ENCODING_COMP_ZLIB
                | MATROSKA_TRACK_ENCODING_COMP_LZO
                | MATROSKA_TRACK_ENCODING_COMP_HEADERSTRIP
        ) {
            // Unsupported (e.g. BZLIB is not built here either).
            tr.encodings[0].scope = 0;
        } else if !tr.codec_priv.is_empty() && enc.scope & 2 != 0 {
            match Self::decode_buffer(&tr.codec_priv, &tr.encodings) {
                Ok(decoded) => tr.codec_priv = decoded,
                Err(_) => tr.codec_priv.clear(),
            }
        }
        // Read the (possibly cleared) scope back: an unsupported encoding
        // sets it to 0 and must not trigger block decoding.
        let scope = tr.encodings[0].scope;
        tr.needs_decoding = enc.type_ == 0
            && scope & 1 != 0
            && (enc.compression_algo != MATROSKA_TRACK_ENCODING_COMP_HEADERSTRIP
                || !enc.compression_settings.is_empty());
        key_id
    }

    /// `matroska_decode_buffer()`: undo one content encoding.
    fn decode_buffer(buf: &[u8], encodings: &[TrackEncoding]) -> Result<Vec<u8>, i32> {
        if buf.len() >= 10_000_000 {
            return Err(AVERROR_INVALIDDATA);
        }
        let Some(enc) = encodings.first() else {
            return Ok(buf.to_vec());
        };
        match enc.compression_algo {
            MATROSKA_TRACK_ENCODING_COMP_HEADERSTRIP => {
                if enc.compression_settings.is_empty() {
                    return Ok(buf.to_vec());
                }
                let mut out =
                    Vec::with_capacity(enc.compression_settings.len() + buf.len());
                out.extend_from_slice(&enc.compression_settings);
                out.extend_from_slice(buf);
                Ok(out)
            }
            MATROSKA_TRACK_ENCODING_COMP_ZLIB => {
                crate::inflate::inflate_zlib(buf).map_err(|_| AVERROR_INVALIDDATA)
            }
            MATROSKA_TRACK_ENCODING_COMP_LZO => {
                // matroska_decode_buffer(): retry with a 3x larger output buffer
                // while av_lzo1x_decode() reports AV_LZO_OUTPUT_FULL and the
                // buffer is still below 10 MB.
                let mut pkt_size = buf.len() as i32;
                let mut pkt_data: Vec<u8>;
                let mut olen: i32;
                let result: i32;
                loop {
                    let insize = buf.len() as i32;
                    pkt_size *= 3;
                    olen = pkt_size;
                    pkt_data =
                        vec![0u8; pkt_size as usize + crate::lzo::AV_LZO_OUTPUT_PADDING];
                    let mut inlen = insize;
                    let res =
                        crate::lzo::av_lzo1x_decode(&mut pkt_data, &mut olen, buf, &mut inlen);
                    if res != AV_LZO_OUTPUT_FULL || pkt_size >= 10_000_000 {
                        result = res;
                        break;
                    }
                }
                if result != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                pkt_size -= olen;
                pkt_data.truncate(pkt_size as usize);
                Ok(pkt_data)
            }
            // BZLIB has no port in this workspace.
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    /// `AV_RL32(ptr)` over CodecPrivate with zero padding past the end (the C
    /// buffer carries `AV_INPUT_BUFFER_PADDING_SIZE` zero bytes).
    fn qt_rl32(data: &[u8], off: usize) -> u32 {
        let mut b = [0u8; 4];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = data.get(off + i).copied().unwrap_or(0);
        }
        u32::from_le_bytes(b)
    }

    /// `AV_RB16(ptr)` over CodecPrivate with zero padding past the end.
    fn qt_rb16(data: &[u8], off: usize) -> u16 {
        let hi = data.get(off).copied().unwrap_or(0);
        let lo = data.get(off + 1).copied().unwrap_or(0);
        u16::from_be_bytes([hi, lo])
    }

    /// `get_qt_codec()` (matroskadec.c): select the mov video/audio tag table,
    /// normalize noncompliant private data that starts with the fourcc by
    /// expanding/shifting the data by 4 bytes and storing the data size at
    /// the start, then resolve the fourcc.
    fn get_qt_codec(tr: &mut TrackState) -> (u32, i32) {
        // MATROSKA_TRACK_TYPE_VIDEO == 1.
        let codec_tags: &[crate::riff::CodecTag] = if tr.track_type == 1 {
            MOV_VIDEO_TAGS
        } else {
            MOV_AUDIO_TAGS
        };
        if ff_codec_get_id(codec_tags, Self::qt_rl32(&tr.codec_priv, 0)) != 0 {
            let size = tr.codec_priv.len() + 4;
            let mut realloc = Vec::with_capacity(size);
            realloc.extend_from_slice(&(size as u32).to_be_bytes());
            realloc.extend_from_slice(&tr.codec_priv);
            tr.codec_priv = realloc;
        }
        let fourcc = Self::qt_rl32(&tr.codec_priv, 4);
        let codec_id = ff_codec_get_id(codec_tags, fourcc);
        (fourcc, codec_id)
    }

    /// `matroska_deliver_packet()`: attach the pending palette side data (one
    /// packet only) to the delivered packet.
    fn deliver_packet(&mut self, mut pkt: AVPacket) -> AVPacket {
        let si = pkt.stream_index.max(0) as usize;
        if let Some(track) = self.tracks.iter_mut().find(|t| t.stream_index == Some(si)) {
            if track.has_palette {
                let mut pal = Vec::with_capacity(crate::qtpalette::AVPALETTE_SIZE);
                for entry in track.palette {
                    pal.extend_from_slice(&entry.to_le_bytes());
                }
                pkt.side_data.push((AV_PKT_DATA_PALETTE, pal));
                track.has_palette = false;
            }
        }
        pkt
    }

    /// `matroska_aac_profile()`.
    fn aac_profile(codec_id: &str) -> i32 {
        const AAC_PROFILES: [&str; 3] = ["MAIN", "LC", "SSR"];
        let mut profile = 0;
        while profile < AAC_PROFILES.len() {
            if codec_id.contains(AAC_PROFILES[profile]) {
                break;
            }
            profile += 1;
        }
        profile as i32 + 1
    }

    /// `matroska_aac_sri()`.
    fn aac_sri(samplerate: i32) -> i32 {
        let mut sri = 0;
        while sri < FF_MPEG4AUDIO_SAMPLE_RATES.len() {
            if FF_MPEG4AUDIO_SAMPLE_RATES[sri] == samplerate {
                break;
            }
            sri += 1;
        }
        sri as i32
    }

    /// `matroska_parse_flac()`: keep `fLaC` + STREAMINFO as CodecPrivate
    /// extradata, parse the trailing metadata blocks for the channel mask.
    /// Returns the `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` when valid.
    fn parse_flac(tr: &mut TrackState, extradata_offset: &mut usize) -> Option<u64> {
        const FLAC_STREAMINFO_SIZE: usize = 34;
        let size = tr.codec_priv.len();
        if size < 8 + FLAC_STREAMINFO_SIZE || tr.codec_priv[4] & 0x7F != 0 {
            // "Invalid FLAC private data"
            tr.codec_priv.clear();
            return None;
        }
        *extradata_offset = 8;
        let kept = 8 + FLAC_STREAMINFO_SIZE;
        let mut p = kept;
        let mut ch_mask = None;
        while size - p >= 4 {
            let block_type = tr.codec_priv[p] & 0x7F;
            let block_size = u32::from_be_bytes([
                0,
                tr.codec_priv[p + 1],
                tr.codec_priv[p + 2],
                tr.codec_priv[p + 3],
            ]) as usize;
            p += 4;
            if block_size > size - p {
                break;
            }
            if block_type == 4 {
                // VORBIS_COMMENT
                let block = &tr.codec_priv[p..p + block_size];
                if let Some(mask) = Self::vorbis_channel_mask(block) {
                    ch_mask = Some(mask);
                }
            }
            p += block_size;
        }
        tr.codec_priv.truncate(kept);
        ch_mask
    }

    /// The `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` value of a Vorbis comment
    /// block (`strtol(value, NULL, 0)`), or `None` when absent/invalid.
    fn vorbis_channel_mask(block: &[u8]) -> Option<u64> {
        if block.len() < 4 {
            return None;
        }
        let vendor_len = u32::from_le_bytes(block[0..4].try_into().unwrap()) as usize;
        let mut p = 4usize.checked_add(vendor_len)?;
        if p + 4 > block.len() {
            return None;
        }
        let count = u32::from_le_bytes(block[p..p + 4].try_into().unwrap());
        p += 4;
        for _ in 0..count {
            if p + 4 > block.len() {
                break;
            }
            let len = u32::from_le_bytes(block[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            if p + len > block.len() {
                break;
            }
            let entry = &block[p..p + len];
            p += len;
            let Some(eq) = entry.iter().position(|&b| b == b'=') else {
                continue;
            };
            if &entry[..eq] != b"WAVEFORMATEXTENSIBLE_CHANNEL_MASK" {
                continue;
            }
            let value = String::from_utf8_lossy(&entry[eq + 1..]);
            let value = value.trim();
            let parsed = if let Some(hex) = value
                .strip_prefix("0x")
                .or_else(|| value.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).ok()
            } else if let Some(oct) = value.strip_prefix('0') {
                if oct.is_empty() {
                    Some(0)
                } else {
                    u64::from_str_radix(oct, 8).ok()
                }
            } else {
                value.parse::<u64>().ok()
            };
            match parsed {
                Some(mask) if mask != 0 && mask & !0x3ffff == 0 => return Some(mask),
                Some(_) => {
                    // "Invalid value of WAVEFORMATEXTENSIBLE_CHANNEL_MASK"
                    return None;
                }
                None => return None,
            }
        }
        None
    }

    /// `mkv_field_order()` (including the Lavf57.36-57.51 muxer bug
    /// workaround keyed off MuxingApp).
    fn mkv_field_order(muxingapp: Option<&str>, field_order_value: u64) -> i32 {
        let bttb = muxingapp.is_some_and(|s| {
            let Some(rest) = s.strip_prefix("Lavf57.") else {
                return false;
            };
            let mut parts = rest.split('.');
            let (Some(minor), Some(micro)) = (parts.next(), parts.next()) else {
                return false;
            };
            let digits = |t: &str| -> Option<i32> {
                let end = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
                t[..end].parse().ok()
            };
            match (digits(minor), digits(micro)) {
                (Some(minor), Some(micro)) => (36..=51).contains(&minor) && micro >= 100,
                _ => false,
            }
        });
        match field_order_value {
            0 => field_order::PROGRESSIVE,
            2 => field_order::UNKNOWN,
            1 => field_order::TT,
            6 => field_order::BB,
            14 => {
                if bttb {
                    field_order::TB
                } else {
                    field_order::BT
                }
            }
            9 => {
                if bttb {
                    field_order::BT
                } else {
                    field_order::TB
                }
            }
            _ => field_order::UNKNOWN,
        }
    }

    /// `mkv_stereo_mode_display_mul()`.
    fn stereo_mode_display_mul(stereo_mode: u64) -> (i64, i64) {
        match stereo_mode {
            // mono, checkerboard_rl/lr, block_rl/lr
            0 | 4 | 5 | 13 | 14 => (1, 1),
            // right_left, left_right, col_interleaved_rl/lr
            1 | 11 | 8 | 9 => (2, 1),
            // bottom_top, top_bottom, row_interleaved_rl/lr
            2 | 3 | 6 | 7 => (1, 2),
            _ => (1, 1),
        }
    }

    /// `matroska_parse_tracks()`: materialise the accepted tracks as streams.
    fn build_streams(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        for i in 0..self.tracks.len() {
            let mut tr = self.tracks[i].clone();
            // Sanity checks.
            if !matches!(tr.track_type, 1 | 2 | 0x11 | 0x21) {
                continue;
            }
            if tr.codec_id_str.is_empty() {
                continue;
            }
            let first = tr.codec_id_str.as_bytes()[0];
            let consistent = match tr.track_type {
                2 => first == b'A',
                1 => first == b'V',
                0x11 | 0x21 => first == b'D' || first == b'S',
                _ => false,
            };
            if !consistent {
                continue;
            }
            if tr.track_type == 2
                && (tr.sample_rate < 0 || f64::from(tr.sample_rate).is_nan())
            {
                tr.sample_rate = 8000;
            }
            if tr.track_type == 1 {
                if tr.default_duration_ns == 0 && tr.frame_rate > 0.0 {
                    let default_duration = 1_000_000_000.0 / tr.frame_rate;
                    if default_duration <= u64::MAX as f64 && default_duration >= 0.0 {
                        tr.default_duration_ns = default_duration as i64;
                    }
                }
                // Coded dimensions sanity: cropped sides must stay inside
                // the pixel dimensions (strict compliance not modelled).
                let has_dimensions = tr.width != 0 || tr.height != 0;
                let (cl, cr, ct, cb) = (
                    tr.pixel_crop[0],
                    tr.pixel_crop[1],
                    tr.pixel_crop[2],
                    tr.pixel_crop[3],
                );
                if cl >= i64::from(i32::MAX) - cr
                    || ct >= i64::from(i32::MAX) - cb
                    || cl + cr >= i64::from(tr.width) + i64::from(!has_dimensions)
                    || ct + cb >= i64::from(tr.height) + i64::from(!has_dimensions)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else if tr.track_type == 2 && tr.out_sample_rate == 0 {
                tr.out_sample_rate = tr.sample_rate;
            }
            let key_id = Self::parse_content_encodings(&mut tr);
            let Some(mut spec) = self.stream_spec(&mut tr)? else {
                continue;
            };
            spec.disposition = track_dispositions(&tr);
            if tr.language != "und" {
                list_set(&mut spec.metadata, "language", Some(&tr.language));
            }
            list_set(&mut spec.metadata, "title", tr.name.as_deref());
            if let Some(key_id) = key_id {
                list_set(&mut spec.metadata, "enc_key_id", Some(&key_id));
            }

            let idx = {
                let st = ctx.new_stream();
                st.codecpar.codec_type = spec.codec_type;
                st.codecpar.codec_id = spec.codec_id;
                st.codecpar.codec_tag = spec.codec_tag;
                st.codecpar.extradata = spec.extradata.unwrap_or_default();
                st.codecpar.width = spec.width;
                st.codecpar.height = spec.height;
                st.codecpar.sample_rate = spec.sample_rate;
                st.codecpar.ch_layout = ChannelLayout {
                    mask: spec.ch_mask,
                    nb_channels: spec.channels,
                };
                st.codecpar.bits_per_coded_sample = spec.bits_per_coded_sample;
                st.codecpar.format = spec.format;
                st.codecpar.profile = spec.profile;
                st.codecpar.block_align = spec.block_align;
                st.codecpar.bit_rate = spec.bit_rate;
                st.codecpar.initial_padding = spec.initial_padding;
                st.codecpar.seek_preroll = spec.seek_preroll;
                st.codecpar.field_order = spec.field_order;
                st.codecpar.color_range = spec.color_range;
                st.codecpar.color_primaries = spec.color_primaries;
                st.codecpar.color_trc = spec.color_trc;
                st.codecpar.color_space = spec.color_space;
                st.time_base = spec.time_base;
                st.disposition = spec.disposition;
                st.metadata = spec.metadata;
                st.sample_aspect_ratio = spec.sample_aspect_ratio;
                st.avg_frame_rate = spec.avg_frame_rate;
                st.r_frame_rate = spec.r_frame_rate;
                st.index as usize
            };
            // Keep the track mutations made while parsing (codec private
            // decoding, time base derived fields, default duration, ...).
            self.tracks[i] = tr;
            self.tracks[i].stream_index = Some(idx);
        }
        Ok(())
    }

    /// The codec-specific half of `matroska_parse_tracks()` for one track.
    /// `None` means `SKIP_TRACK`.
    fn stream_spec(&mut self, tr: &mut TrackState) -> Result<Option<StreamSpec>, i32> {
        let mut spec = StreamSpec::default();
        let mut extradata_offset = 0usize;
        let mut ch_layout = ChannelLayout::default();
        spec.codec_id = mkv_codec_id_from_string(&tr.codec_id_str);

        // avpriv_set_pts_info(st, 64, time_scale * track->time_scale, 1e9)
        if tr.time_scale < 0.01 {
            tr.time_scale = 1.0;
        }
        let time_scale = self.timestamp_scale_ns as f64 * tr.time_scale;
        if time_scale > u32::MAX as f64 {
            return Err(AVERROR_INVALIDDATA);
        }
        spec.time_base = stream_timebase(time_scale);
        tr.codec_delay_in_track_tb = rustmpeg_util::av_rescale_q(
            tr.codec_delay as i64,
            AVRational::new(1, 1_000_000_000),
            spec.time_base,
        );

        match tr.track_type {
            2 => {
                if !self.parse_audio_codec(tr, &mut spec, &mut extradata_offset, &mut ch_layout)? {
                    return Ok(None);
                }
                spec.codec_type = AVMEDIA_TYPE_AUDIO;
                spec.sample_rate = tr.out_sample_rate;
                // channel layout may be already set by codec private checks above
                // (av_channel_layout_check(): nb_channels > 0 and, for a native
                // mask, popcount(mask) == nb_channels; mask == 0 is UNSPEC).
                let layout_valid = ch_layout.nb_channels > 0
                    && (ch_layout.mask == 0
                        || ch_layout.mask.count_ones() as i32 == ch_layout.nb_channels);
                if !layout_valid {
                    // order = AV_CHANNEL_ORDER_UNSPEC; nb_channels = track->audio.channels
                    ch_layout = ChannelLayout {
                        mask: 0,
                        nb_channels: tr.channels as i32,
                    };
                }
                spec.ch_mask = ch_layout.mask;
                spec.channels = ch_layout.nb_channels;
                if spec.bits_per_coded_sample == 0 {
                    spec.bits_per_coded_sample = tr.bit_depth;
                }
                if tr.codec_delay > 0 {
                    let rate = if spec.codec_id == AV_CODEC_ID_OPUS {
                        48000
                    } else {
                        spec.sample_rate
                    };
                    spec.initial_padding = rustmpeg_util::av_rescale_q(
                        tr.codec_delay as i64,
                        AVRational::new(1, 1_000_000_000),
                        AVRational::new(1, rate),
                    ) as i32;
                }
                if tr.seek_preroll > 0 {
                    spec.seek_preroll = rustmpeg_util::av_rescale_q(
                        tr.seek_preroll as i64,
                        AVRational::new(1, 1_000_000_000),
                        AVRational::new(1, spec.sample_rate),
                    ) as i32;
                }
            }
            1 => {
                if tr.has_color_space {
                    // mkv_parse_video(): the fourcc becomes codec_tag.
                    spec.codec_tag = u32::from_le_bytes(tr.color_space_fourcc);
                }
                self.parse_video_codec(tr, &mut spec, &mut extradata_offset);
                spec.codec_type = AVMEDIA_TYPE_VIDEO;
                spec.width = tr.width;
                spec.height = tr.height;
                if tr.interlaced == 1 {
                    spec.field_order = Self::mkv_field_order(self.muxingapp.as_deref(), tr.field_order);
                } else if tr.interlaced == 2 {
                    spec.field_order = field_order::PROGRESSIVE;
                }
                let (dw_mul, dh_mul) = if tr.stereo_mode != 0 && tr.stereo_mode < 15 {
                    Self::stereo_mode_display_mul(tr.stereo_mode)
                } else {
                    (1, 1)
                };
                let cropped_width = i64::from(tr.width) - tr.pixel_crop[0] - tr.pixel_crop[1];
                let cropped_height = i64::from(tr.height) - tr.pixel_crop[2] - tr.pixel_crop[3];
                if tr.display_unit < 4
                    && tr.display_width != 0
                    && tr.display_height != 0
                    && tr.display_width != -1
                    && tr.display_height != -1
                    && cropped_height
                        < i64::MAX / tr.display_width.max(1) / dw_mul.max(1)
                    && cropped_width
                        < i64::MAX / tr.display_height.max(1) / dh_mul.max(1)
                {
                    let (n, d, _) = rustmpeg_util::av_reduce(
                        cropped_height * tr.display_width * dw_mul,
                        cropped_width * tr.display_height * dh_mul,
                        i32::MAX as i64,
                    );
                    spec.sample_aspect_ratio = AVRational::new(n, d);
                }
                if tr.default_duration_ns != 0 {
                    let (n, d, _) = rustmpeg_util::av_reduce(
                        1_000_000_000,
                        tr.default_duration_ns,
                        30000,
                    );
                    spec.avg_frame_rate = AVRational::new(n, d);
                    if i64::from(n) < i64::from(d) * 1000 && i64::from(n) > i64::from(d) * 5 {
                        spec.r_frame_rate = spec.avg_frame_rate;
                    }
                }
                if tr.stereo_mode != 0 && tr.stereo_mode < 15 {
                    list_set(
                        &mut spec.metadata,
                        "stereo_mode",
                        Some(MATROSKA_VIDEO_STEREO_MODE[tr.stereo_mode as usize]),
                    );
                }
                if tr.alpha_mode != 0 {
                    list_set(&mut spec.metadata, "alpha_mode", Some("1"));
                }
                let color = &tr.color;
                if color.matrix_coefficients != rustmpeg_codec_core::codec_par::color::SPC_RESERVED as u64 {
                    spec.color_space = color.matrix_coefficients as i32;
                }
                if color.primaries != 0 && color.primaries != 3 {
                    spec.color_primaries = color.primaries as i32;
                }
                if color.transfer_characteristics != 0 && color.transfer_characteristics != 3 {
                    spec.color_trc = color.transfer_characteristics as i32;
                }
                if color.range != 0 && color.range <= 2 {
                    spec.color_range = color.range as i32;
                }
                if spec.codec_id == AV_CODEC_ID_RAWVIDEO {
                    // Local extension: the raw pixel format is recovered
                    // from the Matroska colour space fourcc.
                    spec.format = pix_fmt_from_fourcc(&tr.color_space_fourcc);
                }
            }
            0x11 => {
                self.parse_subtitle_codec(tr, &mut spec);
                spec.codec_type = AVMEDIA_TYPE_SUBTITLE;
                if tr.flag_text_descriptions != 0 {
                    spec.disposition |= disposition::DESCRIPTIONS;
                }
            }
            0x21 => {
                // Metadata tracks only take the subtitle path for WebVTT
                // (`type = MATROSKA_TRACK_TYPE_SUBTITLE` override).
                if spec.codec_id == AV_CODEC_ID_WEBVTT {
                    self.parse_subtitle_codec(tr, &mut spec);
                    spec.codec_type = AVMEDIA_TYPE_SUBTITLE;
                    if tr.flag_text_descriptions != 0 {
                        spec.disposition |= disposition::DESCRIPTIONS;
                    }
                }
            }
            _ => {
                spec.codec_type = AVMEDIA_TYPE_DATA;
            }
        }

        if spec.extradata.is_none() && tr.codec_priv.len() > extradata_offset {
            spec.extradata = Some(tr.codec_priv[extradata_offset..].to_vec());
        }
        Ok(Some(spec))
    }

    /// `mka_parse_audio()`'s codec half. `Ok(false)` is `SKIP_TRACK`.
    fn parse_audio_codec(
        &mut self,
        tr: &mut TrackState,
        spec: &mut StreamSpec,
        extradata_offset: &mut usize,
        ch_layout: &mut ChannelLayout,
    ) -> Result<bool, i32> {
        let mut generated: Option<Vec<u8>> = None;
        if tr.codec_id_str == "A_MS/ACM" && tr.codec_priv.len() >= 14 {
            // mka_parse_audio_codec(): A_MS/ACM -> ff_get_wav_header().
            let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
                AVMEDIA_TYPE_AUDIO,
                AV_CODEC_ID_NONE,
            );
            ff_get_wav_header(
                &mut par,
                &tr.codec_priv,
                tr.codec_priv.len() as i32,
                false,
            )?;
            spec.codec_id = par.codec_id;
            spec.codec_tag = par.codec_tag;
            spec.bits_per_coded_sample = par.bits_per_coded_sample;
            spec.sample_rate = par.sample_rate;
            spec.block_align = par.block_align;
            spec.bit_rate = par.bit_rate;
            *ch_layout = par.ch_layout;
            if !par.extradata.is_empty() {
                spec.extradata = Some(par.extradata);
            }
            *extradata_offset = tr.codec_priv.len().min(18);
            return Ok(true);
        } else if tr.codec_id_str == "A_QUICKTIME" && tr.codec_priv.len() >= 32 {
            // mka_parse_audio_codec(): A_QUICKTIME, normally 36 bytes but
            // noncompliant private data of at least 32 bytes is allowed.
            let (mut fourcc, mut codec_id) = Self::get_qt_codec(tr);
            let sample_size = Self::qt_rb16(&tr.codec_priv, 26);
            if fourcc == 0 {
                if sample_size == 8 {
                    fourcc = mktag(b'r', b'a', b'w', b' ');
                    codec_id = ff_codec_get_id(MOV_AUDIO_TAGS, fourcc);
                } else if sample_size == 16 {
                    fourcc = mktag(b't', b'w', b'o', b's');
                    codec_id = ff_codec_get_id(MOV_AUDIO_TAGS, fourcc);
                }
            }
            if (fourcc == mktag(b't', b'w', b'o', b's')
                || fourcc == mktag(b's', b'o', b'w', b't'))
                && sample_size == 8
            {
                codec_id = AV_CODEC_ID_PCM_S8;
            }
            spec.codec_id = codec_id;
            spec.codec_tag = fourcc;
            return Ok(true);
        }
        match spec.codec_id {
            AV_CODEC_ID_PCM_S16BE => match tr.bit_depth {
                8 => spec.codec_id = AV_CODEC_ID_PCM_U8,
                24 => spec.codec_id = AV_CODEC_ID_PCM_S24BE,
                32 => spec.codec_id = AV_CODEC_ID_PCM_S32BE,
                _ => {}
            },
            AV_CODEC_ID_PCM_S16LE => match tr.bit_depth {
                8 => spec.codec_id = AV_CODEC_ID_PCM_U8,
                24 => spec.codec_id = AV_CODEC_ID_PCM_S24LE,
                32 => spec.codec_id = AV_CODEC_ID_PCM_S32LE,
                _ => {}
            },
            AV_CODEC_ID_PCM_F32LE => {
                if tr.bit_depth == 64 {
                    spec.codec_id = AV_CODEC_ID_PCM_F64LE;
                }
            }
            AV_CODEC_ID_AAC => {
                if tr.codec_priv.is_empty() {
                    let profile = Self::aac_profile(&tr.codec_id_str);
                    let mut sri = Self::aac_sri(tr.sample_rate);
                    let mut e = vec![
                        ((profile << 3) | ((sri & 0x0E) >> 1)) as u8,
                        ((((sri & 0x01) << 7) as u64) | ((tr.channels as u64) << 3)) as u8,
                    ];
                    if tr.codec_id_str.contains("SBR") {
                        sri = Self::aac_sri(tr.out_sample_rate);
                        e.extend_from_slice(&[0x56, 0xE5, (0x80 | (sri << 3)) as u8]);
                    }
                    generated = Some(e);
                }
            }
            AV_CODEC_ID_ALAC => {
                if !tr.codec_priv.is_empty() && tr.codec_priv.len() < i32::MAX as usize - 12 {
                    let total = 12 + tr.codec_priv.len();
                    let mut e = vec![0u8; total];
                    e[0..4].copy_from_slice(&(total as u32).to_be_bytes());
                    e[4..8].copy_from_slice(b"alac");
                    // e[8..12] = tag version 0
                    e[12..].copy_from_slice(&tr.codec_priv);
                    generated = Some(e);
                }
            }
            AV_CODEC_ID_TTA => {
                if tr.channels > u16::MAX as i32 || tr.bit_depth > u16::MAX as i32 {
                    // Skipped when AV_EF_EXPLODE is off (default).
                    return Ok(false);
                }
                if tr.out_sample_rate < 0 {
                    return Ok(false);
                }
                let sr = tr.out_sample_rate;
                let duration = rustmpeg_util::av_rescale(
                    (self.duration * self.timestamp_scale_ns as f64) as i64,
                    sr as i64,
                    1_000_000 * 1000,
                );
                let mut e = Vec::with_capacity(22);
                e.extend_from_slice(b"TTA1");
                e.extend_from_slice(&1u16.to_le_bytes());
                e.extend_from_slice(&(tr.channels as u16).to_le_bytes());
                e.extend_from_slice(&(tr.bit_depth as u16).to_le_bytes());
                e.extend_from_slice(&(sr as u32).to_le_bytes());
                e.extend_from_slice(&(duration as u32).to_le_bytes());
                generated = Some(e);
            }
            AV_CODEC_ID_RA_144 => {
                tr.out_sample_rate = 8000;
                tr.channels = 1;
            }
            AV_CODEC_ID_FLAC => {
                if !tr.codec_priv.is_empty() {
                    if let Some(mask) = Self::parse_flac(tr, extradata_offset) {
                        // av_channel_layout_from_mask(&st->codecpar->ch_layout, mask)
                        *ch_layout = ChannelLayout::from_mask(mask);
                    }
                }
            }
            AV_CODEC_ID_WAVPACK => {
                if tr.codec_priv.len() < 2 {
                    // "Assuming WavPack version 4.10 ..."
                    generated = Some(0x0410u16.to_le_bytes().to_vec());
                }
            }
            _ => {}
        }
        if let Some(e) = generated {
            spec.extradata = Some(e);
        }
        Ok(true)
    }

    /// `mkv_parse_video()`'s codec half.
    fn parse_video_codec(
        &self,
        tr: &mut TrackState,
        spec: &mut StreamSpec,
        extradata_offset: &mut usize,
    ) {
        if tr.codec_id_str == "V_MS/VFW/FOURCC" && tr.codec_priv.len() >= 40 {
            // VFW extradata is padded to an even length, yet the size field
            // contains the real length.
            let size = u32::from_le_bytes([
                tr.codec_priv[0],
                tr.codec_priv[1],
                tr.codec_priv[2],
                tr.codec_priv[3],
            ]);
            if size & 1 != 0 && size == tr.codec_priv.len() as u32 - 1 {
                tr.codec_priv.pop();
            }
            tr.ms_compat = true;
            spec.bits_per_coded_sample =
                i32::from(u16::from_le_bytes([tr.codec_priv[14], tr.codec_priv[15]]));
            spec.codec_tag = u32::from_le_bytes([
                tr.codec_priv[16],
                tr.codec_priv[17],
                tr.codec_priv[18],
                tr.codec_priv[19],
            ]);
            spec.codec_id = ff_codec_get_id(BMP_TAGS, spec.codec_tag);
            if spec.codec_id == AV_CODEC_ID_NONE {
                spec.codec_id = ff_codec_get_id(MOV_VIDEO_TAGS, spec.codec_tag);
            }
            *extradata_offset = 40;
            return;
        } else if tr.codec_id_str == "V_QUICKTIME" && tr.codec_priv.len() >= 21 {
            // mkv_parse_video_codec(): V_QUICKTIME via get_qt_codec().
            let (mut fourcc, mut codec_id) = Self::get_qt_codec(tr);
            if codec_id == AV_CODEC_ID_NONE
                && fourcc == mktag(b'S', b'M', b'I', b' ')
            {
                fourcc = mktag(b'S', b'V', b'Q', b'3');
                codec_id = ff_codec_get_id(MOV_VIDEO_TAGS, fourcc);
            }
            spec.codec_id = codec_id;
            // codec_id == AV_CODEC_ID_NONE: upstream logs
            // "mov FourCC not found %s." and keeps going.
            if tr.codec_priv.len() >= 86 {
                let mut bit_depth = u32::from(Self::qt_rb16(&tr.codec_priv, 82));
                let mut io = crate::qtpalette::QtPaletteIo::new(&tr.codec_priv);
                if crate::qtpalette::ff_get_qtpalette(codec_id, &mut io, &mut tr.palette) != 0 {
                    bit_depth &= 0x1F;
                    tr.has_palette = true;
                }
                spec.bits_per_coded_sample = bit_depth as i32;
            }
            spec.codec_tag = fourcc;
            return;
        }
        match spec.codec_id {
            AV_CODEC_ID_RV10 | AV_CODEC_ID_RV20 | AV_CODEC_ID_RV30 | AV_CODEC_ID_RV40 => {
                *extradata_offset = 26;
            }
            AV_CODEC_ID_PRORES => {
                if tr.codec_priv.len() == 4 {
                    spec.codec_tag = u32::from_le_bytes([
                        tr.codec_priv[0],
                        tr.codec_priv[1],
                        tr.codec_priv[2],
                        tr.codec_priv[3],
                    ]);
                }
            }
            AV_CODEC_ID_VP9 => {
                // No value stored in CodecPrivate is needed: not extradata.
                tr.codec_priv.clear();
            }
            _ => {}
        }
    }

    /// `mkv_parse_subtitle_codec()`.
    fn parse_subtitle_codec(&self, tr: &mut TrackState, spec: &mut StreamSpec) {
        match spec.codec_id {
            AV_CODEC_ID_ARIB_CAPTION => {
                if tr.codec_priv.len() == 3 {
                    let component_tag = tr.codec_priv[0];
                    let data_component_id =
                        u16::from_be_bytes([tr.codec_priv[1], tr.codec_priv[2]]);
                    match data_component_id {
                        0x0008 => {
                            if (0x30..=0x37).contains(&component_tag) {
                                spec.profile =
                                    rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_A;
                            }
                        }
                        0x0012 => {
                            if component_tag == 0x87 {
                                spec.profile =
                                    rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_C;
                            }
                        }
                        _ => {}
                    }
                    tr.codec_priv.clear();
                }
            }
            AV_CODEC_ID_WEBVTT => match tr.codec_id_str.as_str() {
                "D_WEBVTT/CAPTIONS" => spec.disposition |= disposition::CAPTIONS,
                "D_WEBVTT/DESCRIPTIONS" => spec.disposition |= disposition::DESCRIPTIONS,
                "D_WEBVTT/METADATA" => spec.disposition |= disposition::METADATA,
                _ => {}
            },
            _ => {}
        }
    }

    /// Parse one Cluster's children into [`Self::pending`]. Returns the
    /// position where parsing stopped: for an unknown-length Cluster, the
    /// start of the next level-1 element (EBML unknown-length levels end when
    /// an element from an upper level is encountered).
    fn parse_cluster(
        &mut self,
        ctx: &AVFormatContext,
        data: &[u8],
        start: usize,
        end: usize,
        unknown_length: bool,
    ) -> Result<usize, i32> {
        self.cluster_timecode = 0;
        let mut p = start;
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            if unknown_length && is_level1_id(id) {
                return Ok(p);
            }
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_CLUSTER_TIMECODE => {
                    self.cluster_timecode = Self::uint(data, ds, elem_end, 0);
                }
                ID_SIMPLEBLOCK => {
                    let payload = Self::payload(data, ds, elem_end);
                    // matroska_parse_cluster(): block->bin.size > 0.
                    if !payload.is_empty() {
                        // EbmlBin.pos is the payload start (pos_alt after
                        // the id+length header).
                        self.parse_block(
                            ctx,
                            payload,
                            ds as i64,
                            self.cluster_timecode,
                            0,
                            -1,
                            &[],
                            0,
                        )?;
                    }
                }
                ID_BLOCKGROUP => {
                    let mut block: Option<&[u8]> = None;
                    let mut block_pos = ds;
                    let mut block_duration = 0u64;
                    let mut discard_padding = 0i64;
                    let mut has_reference = false;
                    let mut blockmore: Vec<(u64, Vec<u8>)> = Vec::new();
                    let mut q = ds;
                    while q < elem_end {
                        let (gid, gsz, _ghl, gds) = match Self::elem(data, q) {
                            Ok(v) => v,
                            Err(_) => break,
                        };
                        let gend = Self::master_end(gsz, gds, elem_end);
                        match gid {
                            ID_BLOCK => {
                                block = Some(Self::payload(data, gds, gend));
                                block_pos = gds;
                            }
                            ID_BLOCK_DURATION => {
                                block_duration = Self::uint(data, gds, gend, 0);
                            }
                            ID_DISCARD_PADDING => {
                                discard_padding = Self::sint(data, gds, gend, 0);
                            }
                            ID_BLOCK_REFERENCE => has_reference = true,
                            ID_BLOCK_ADDITIONS => {
                                let mut r = gds;
                                while r < gend {
                                    let (bid, bsz, _bhl, bds) = match Self::elem(data, r) {
                                        Ok(v) => v,
                                        Err(_) => break,
                                    };
                                    let bend = Self::master_end(bsz, bds, gend);
                                    if bid == ID_BLOCK_MORE {
                                        let mut add_id = 1u64;
                                        let mut additional: &[u8] = &[];
                                        let mut s = bds;
                                        while s < bend {
                                            let (mid, msz, _mhl, mds) =
                                                match Self::elem(data, s) {
                                                    Ok(v) => v,
                                                    Err(_) => break,
                                                };
                                            let mend = Self::master_end(msz, mds, bend);
                                            match mid {
                                                ID_BLOCK_ADD_ID => {
                                                    add_id = Self::uint(data, mds, mend, 1);
                                                }
                                                ID_BLOCK_ADDITIONAL => {
                                                    additional = Self::payload(data, mds, mend);
                                                }
                                                _ => {}
                                            }
                                            s = mend;
                                            if msz < 0 {
                                                break;
                                            }
                                        }
                                        blockmore.push((add_id, additional.to_vec()));
                                    }
                                    r = bend;
                                    if bsz < 0 {
                                        break;
                                    }
                                }
                            }
                            _ => {} // CodecState is EBML_NONE
                        }
                        q = gend;
                        if gsz < 0 {
                            break;
                        }
                    }
                    if let Some(payload) = block {
                        if !payload.is_empty() {
                            // is_keyframe = block->non_simple ? reference.count == 0 : -1
                            let is_keyframe = i32::from(!has_reference);
                            self.parse_block(
                                ctx,
                                payload,
                                block_pos as i64,
                                self.cluster_timecode,
                                block_duration,
                                is_keyframe,
                                &blockmore,
                                discard_padding,
                            )?;
                        }
                    }
                }
                ID_CLUSTER_POSITION | ID_CLUSTER_PREV_SIZE => {}
                _ => {}
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        Ok(p)
    }

    /// `matroska_parse_laces()`: split the lace sizes of a block payload
    /// (starting at the lace header). Returns the bytes consumed by the lace
    /// header and the lace sizes.
    fn parse_laces(
        data: &[u8],
        size: usize,
        lace_type: u8,
    ) -> Result<(usize, Vec<usize>), i32> {
        if lace_type == 0 {
            return Ok((0, vec![size]));
        }
        if size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let laces = data[0] as usize + 1;
        let mut p = 1usize;
        let mut remaining = size - 1;
        let mut lace_size = vec![0usize; laces];
        match lace_type {
            1 => {
                // Xiph lacing
                let mut total = 0usize;
                for n in 0..laces - 1 {
                    lace_size[n] = 0;
                    loop {
                        if remaining <= total {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let temp = data[p];
                        p += 1;
                        total += temp as usize;
                        lace_size[n] += temp as usize;
                        remaining -= 1;
                        if temp != 0xFF {
                            break;
                        }
                    }
                }
                if remaining < total {
                    return Err(AVERROR_INVALIDDATA);
                }
                lace_size[laces - 1] = remaining - total;
            }
            2 => {
                // fixed-size lacing
                if remaining % laces != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for n in 0..laces {
                    lace_size[n] = remaining / laces;
                }
            }
            3 => {
                // EBML lacing
                let (num, n) = Self::ebml_num(data, p, 8)?;
                p += n;
                if num > i32::MAX as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut total = num;
                lace_size[0] = num as usize;
                for n in 1..laces - 1 {
                    let (snum, r) = Self::ebml_sint(data, p)?;
                    p += r;
                    if lace_size[n - 1] as i64 + snum > i32::MAX as i64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    lace_size[n] = (lace_size[n - 1] as i64 + snum) as usize;
                    total += lace_size[n] as u64;
                }
                // Upstream drops the lace-size bytes from `size` before the
                // total check (`data += offset; size -= offset;`).
                let offset = p - 1;
                if remaining < offset + total as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                lace_size[laces - 1] = remaining - offset - total as usize;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        Ok((p, lace_size))
    }

    /// `matroska_parse_block()`: one Block/SimpleBlock payload.
    #[allow(clippy::too_many_arguments)]
    fn parse_block(
        &mut self,
        ctx: &AVFormatContext,
        data: &[u8],
        pos: i64,
        cluster_time: u64,
        block_duration_in: u64,
        is_keyframe_in: i32,
        blockmore: &[(u64, Vec<u8>)],
        discard_padding: i64,
    ) -> Result<(), i32> {
        let (track_no, tn_len) = Self::ebml_num(data, 0, 8)?;
        if data.len() < tn_len + 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let Some(track_idx) = self
            .tracks
            .iter()
            .position(|t| t.track_number as u64 == track_no)
        else {
            return Err(AVERROR_INVALIDDATA);
        };
        let track = self.tracks[track_idx].clone();
        let Some(stream_index) = track.stream_index else {
            // "No stream associated to TrackNumber ... Ignoring Block"
            return Ok(());
        };
        let Some(st) = ctx.streams.get(stream_index) else {
            return Ok(());
        };
        if st.discard >= rustmpeg_format_core::context::discard::ALL {
            return Ok(());
        }
        let st_tb = st.time_base;
        let codec_id = st.codecpar.codec_id;
        let par_sample_rate = st.codecpar.sample_rate;
        let par_frame_size = st.codecpar.frame_size;

        let mut block_duration = block_duration_in.min(i64::MAX as u64);
        let block_time = i16::from_be_bytes([data[tn_len], data[tn_len + 1]]) as i64;
        let flags = data[tn_len + 2];
        let mut is_keyframe = is_keyframe_in;
        if is_keyframe == -1 {
            is_keyframe = if flags & 0x80 != 0 {
                rustmpeg_util::pkt_flag::KEY
            } else {
                0
            };
        }

        let mut timecode: u64 = AV_NOPTS_VALUE as u64;
        let valid_ts = cluster_time != u64::MAX
            && (block_time >= 0 || cluster_time >= (-block_time) as u64);
        if valid_ts {
            let cluster_in_track_tb = cluster_time as f64 / track.time_scale;
            let tc =
                cluster_in_track_tb + block_time as f64 - track.codec_delay_in_track_tb as f64;
            timecode = tc as i64 as u64;
            if track.track_type == 0x11 && (timecode as i64) < track.end_timecode as i64 {
                // overlapping subtitles are not key frames
                is_keyframe = 0;
            }
        }

        if self.skip_to_keyframe && track.track_type != 0x11 {
            // Compare signed timecodes (codec delay can make them negative).
            if (timecode as i64) < self.skip_to_timecode {
                return Ok(());
            }
            if is_keyframe != 0 {
                self.skip_to_keyframe = false;
            }
        }

        let (lace_off, lace_sizes) =
            Self::parse_laces(&data[tn_len + 3..], data.len() - tn_len - 3, (flags & 0x06) >> 1)?;
        let laces = lace_sizes.len();
        let mut off = tn_len + 3 + lace_off;

        let mut trust_default_duration = track.default_duration_ns != 0;
        if track.sample_rate == 8000 && trust_default_duration {
            if codec_id == AV_CODEC_ID_AC3
                && (track.sample_rate != par_sample_rate || par_frame_size == 0)
            {
                trust_default_duration = false;
            }
        }
        if block_duration == 0 && trust_default_duration {
            block_duration = rustmpeg_util::av_rescale_q(
                track.default_duration_ns * laces as i64,
                AVRational::new(1, 1_000_000_000),
                st_tb,
            ) as u64;
        }
        if valid_ts {
            let end = (timecode.wrapping_add(block_duration)) as u64;
            self.tracks[track_idx].end_timecode = self.tracks[track_idx].end_timecode.max(end);
        }

        for n in 0..laces {
            let lace_duration = block_duration
                .wrapping_mul(n as u64 + 1)
                / laces as u64
                - block_duration.wrapping_mul(n as u64) / laces as u64;
            let sz = lace_sizes[n];
            if off + sz > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut frame = data[off..off + sz].to_vec();
            off += sz;
            if track.needs_decoding {
                frame = Self::decode_buffer(&frame, &track.encodings)?;
            }
            if codec_id == AV_CODEC_ID_WAVPACK {
                frame = Self::parse_wavpack(&track, &frame)?;
            }
            if codec_id == AV_CODEC_ID_PRORES
                && (frame.len() < 8
                    || u32::from_be_bytes(frame[4..8].try_into().unwrap())
                        != u32::from_be_bytes(*b"icpf"))
            {
                frame = Self::parse_prores(&frame);
            }
            if codec_id == AV_CODEC_ID_WEBVTT {
                self.parse_webvtt(&frame, timecode, lace_duration, pos, stream_index)?;
            } else if !frame.is_empty() || !blockmore.is_empty() {
                self.make_packet(
                    &frame,
                    timecode,
                    lace_duration,
                    pos,
                    stream_index,
                    is_keyframe,
                    track.ms_compat,
                    blockmore,
                    discard_padding,
                    par_sample_rate,
                    st_tb,
                    &track,
                );
            }
            if timecode != AV_NOPTS_VALUE as u64 {
                timecode = if lace_duration != 0 {
                    timecode.wrapping_add(lace_duration)
                } else {
                    AV_NOPTS_VALUE as u64
                };
            }
        }
        Ok(())
    }

    /// The packet-building tail of `matroska_parse_frame()`.
    #[allow(clippy::too_many_arguments)]
    fn make_packet(
        &mut self,
        frame: &[u8],
        timecode: u64,
        duration: u64,
        pos: i64,
        stream_index: usize,
        is_keyframe: i32,
        ms_compat: bool,
        blockmore: &[(u64, Vec<u8>)],
        discard_padding: i64,
        sample_rate: i32,
        time_base: AVRational,
        track: &TrackState,
    ) {
        let mut pkt = AVPacket::new(frame);
        pkt.flags = is_keyframe;
        pkt.stream_index = stream_index as i32;
        pkt.time_base = time_base;
        for (id, more) in blockmore {
            if more.is_empty() {
                continue;
            }
            self.add_block_additional(&mut pkt, track, *id, more);
        }
        if discard_padding != 0 {
            let mut side = [0u8; 10];
            let dp = rustmpeg_util::av_rescale_q(
                discard_padding,
                AVRational::new(1, 1_000_000_000),
                AVRational::new(1, sample_rate),
            );
            if dp > 0 {
                side[4..8].copy_from_slice(&(dp as u32).to_le_bytes());
            } else {
                side[0..4].copy_from_slice(&((-dp) as u32).to_le_bytes());
            }
            pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES, side.to_vec()));
        }
        if ms_compat {
            pkt.dts = timecode as i64;
        } else {
            pkt.pts = timecode as i64;
            // compute_pkt_fields() (the generic libavformat layer this crate
            // replaces) fills a missing DTS from the PTS.
            pkt.dts = timecode as i64;
        }
        pkt.pos = pos;
        pkt.duration = duration as i64;
        self.pending.push_back(pkt);
    }

    /// `matroska_parse_block_additional()`: the opaque-side-data path. The
    /// ITU-T T.35 HDR10+/SMPTE 2094 parsing is not ported (the workspace has
    /// no AVDynamicHDRPlus struct here); such payloads are kept as opaque
    /// BlockAdditional side data.
    fn add_block_additional(
        &self,
        pkt: &mut AVPacket,
        track: &TrackState,
        id_in: u64,
        data: &[u8],
    ) {
        let mut id = id_in;
        // A BlockAddID above MaxBlockAdditionID is only an error at strict
        // compliance (default is normal): keep going.
        let mapping = track.block_addition_mappings.iter().find(|m| m.value == id);
        if id != 1 && !self.is_webm && mapping.is_none() {
            // "BlockAddID ... has no mapping. Skipping"
            return;
        }
        if let Some(m) = mapping {
            if m.type_ != 0 {
                id = m.type_;
            }
        }
        let mut side = Vec::with_capacity(data.len() + 8);
        side.extend_from_slice(&id.to_be_bytes());
        side.extend_from_slice(data);
        pkt.side_data.push((AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL, side));
    }

    /// `matroska_parse_wavpack()`: rebuild full WavPack blocks.
    fn parse_wavpack(track: &TrackState, data: &[u8]) -> Result<Vec<u8>, i32> {
        if data.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ver = if track.codec_priv.len() >= 2 {
            u16::from_le_bytes([track.codec_priv[0], track.codec_priv[1]])
        } else {
            0
        };
        let samples = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let mut src = 4usize;
        let mut dst: Vec<u8> = Vec::new();
        while data.len() - src >= 8 {
            let flags = u32::from_le_bytes(data[src..src + 4].try_into().unwrap());
            let crc = u32::from_le_bytes(data[src + 4..src + 8].try_into().unwrap());
            src += 8;
            let multiblock = (flags & 0x1800) != 0x1800;
            let blocksize = if multiblock {
                if data.len() - src < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let b = u32::from_le_bytes(data[src..src + 4].try_into().unwrap());
                src += 4;
                b as usize
            } else {
                data.len() - src
            };
            if blocksize > data.len() - src {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = dst.len();
            dst.resize(start + blocksize + 32, 0);
            dst[start..start + 4].copy_from_slice(b"wvpk");
            dst[start + 4..start + 8].copy_from_slice(&((blocksize as u32) + 24).to_le_bytes());
            dst[start + 8..start + 10].copy_from_slice(&ver.to_le_bytes());
            // track/index_no, total samples, block index stay zero.
            dst[start + 20..start + 24].copy_from_slice(&samples.to_le_bytes());
            dst[start + 24..start + 28].copy_from_slice(&flags.to_le_bytes());
            dst[start + 28..start + 32].copy_from_slice(&crc.to_le_bytes());
            dst[start + 32..start + 32 + blocksize]
                .copy_from_slice(&data[src..src + blocksize]);
            src += blocksize;
        }
        Ok(dst)
    }

    /// `matroska_parse_prores()`: prepend the `icpf` frame header.
    fn parse_prores(data: &[u8]) -> Vec<u8> {
        let dstlen = data.len() + 8;
        let mut out = Vec::with_capacity(dstlen);
        out.extend_from_slice(&(dstlen as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");
        out.extend_from_slice(data);
        out
    }

    /// `matroska_parse_webvtt()`.
    fn parse_webvtt(
        &mut self,
        data: &[u8],
        timecode: u64,
        duration: u64,
        pos: i64,
        stream_index: usize,
    ) -> Result<(), i32> {
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let q = data.len();
        let mut p = 0usize;
        // Identifier line.
        let id_start = p;
        let mut id_len: Option<usize> = None;
        while p < q {
            if data[p] == b'\r' || data[p] == b'\n' {
                id_len = Some(p - id_start);
                if data[p] == b'\r' {
                    p += 1;
                }
                break;
            }
            p += 1;
        }
        if p >= q || data[p] != b'\n' {
            return Err(AVERROR_INVALIDDATA);
        }
        p += 1;
        // Settings line.
        let settings_start = p;
        let mut settings_len: Option<usize> = None;
        while p < q {
            if data[p] == b'\r' || data[p] == b'\n' {
                settings_len = Some(p - settings_start);
                if data[p] == b'\r' {
                    p += 1;
                }
                break;
            }
            p += 1;
        }
        if p >= q || data[p] != b'\n' {
            return Err(AVERROR_INVALIDDATA);
        }
        p += 1;
        // Payload, trailing newlines removed.
        let mut text_end = q;
        while text_end > p {
            let c = data[text_end - 1];
            if c != b'\r' && c != b'\n' {
                break;
            }
            text_end -= 1;
        }
        let mut pkt = AVPacket::new(&data[p..text_end]);
        if let Some(n) = id_len {
            if n > 0 {
                pkt.side_data.push((
                    AV_PKT_DATA_WEBVTT_IDENTIFIER,
                    data[id_start..id_start + n].to_vec(),
                ));
            }
        }
        if let Some(n) = settings_len {
            if n > 0 {
                pkt.side_data.push((
                    AV_PKT_DATA_WEBVTT_SETTINGS,
                    data[settings_start..settings_start + n].to_vec(),
                ));
            }
        }
        pkt.stream_index = stream_index as i32;
        pkt.pts = timecode as i64;
        pkt.duration = duration as i64;
        pkt.pos = pos;
        self.pending.push_back(pkt);
        Ok(())
    }

    /// Read from the in-memory file, keeping [`Self::data`] available to the
    /// packet parser.
    fn read_packet_inner(
        &mut self,
        ctx: &AVFormatContext,
        data: &[u8],
    ) -> Result<AVPacket, i32> {
        if self.resync {
            self.resync = false;
            match Self::resync(data, self.pos) {
                Some(p) => self.pos = p,
                None => {
                    self.done = true;
                    return Err(AVERROR_EOF);
                }
            }
        }
        while self.pos < data.len() {
            let (id, size, _hl, ds) = match Self::elem(data, self.pos) {
                Ok(v) => v,
                Err(_) => match Self::resync(data, self.pos + 1) {
                    Some(p) => {
                        self.pos = p;
                        continue;
                    }
                    None => break,
                },
            };
            let elem_end = Self::master_end(size, ds, data.len());
            if id == ID_CLUSTER {
                // Upstream resynchronises on broken clusters; block errors
                // are ignored here (the cluster scan continues).
                let next = self
                    .parse_cluster(ctx, data, ds, elem_end, size < 0)
                    .unwrap_or(elem_end);
                self.pos = next.max(self.pos + 1);
                if let Some(p) = self.pending.pop_front() {
                    return Ok(self.deliver_packet(p));
                }
            } else {
                self.pos = elem_end.max(self.pos + 1);
            }
            if size < 0 {
                break;
            }
        }
        self.done = true;
        Err(AVERROR_EOF)
    }

    /// `matroska_resync()`: scan forward for the next Cluster id (the C code
    /// reads 32-bit big-endian ids until `MATROSKA_ID_CLUSTER` or EOF).
    fn resync(data: &[u8], from: usize) -> Option<usize> {
        let pattern = ID_CLUSTER.to_be_bytes();
        let mut i = from;
        while i + pattern.len() <= data.len() {
            if data[i..i + pattern.len()] == pattern {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

/// Level-1 element ids of the Segment syntax (`matroska_segment`).
fn is_level1_id(id: u32) -> bool {
    matches!(
        id,
        ID_CLUSTER
            | ID_INFO
            | ID_TRACKS
            | ID_ATTACHMENTS
            | ID_CHAPTERS
            | ID_CUES
            | crate::tags::ID_TAGS
            | ID_SEEKHEAD
            | ID_SEGMENT
    )
}

/// `matroska_parse_tracks()` dispositions from the track flags.
fn track_dispositions(tr: &TrackState) -> i32 {
    let mut disp = 0;
    if tr.flag_default != 0 {
        disp |= disposition::DEFAULT;
    }
    if tr.flag_forced != 0 {
        disp |= disposition::FORCED;
    }
    if tr.flag_comment != 0 {
        disp |= disposition::COMMENT;
    }
    if tr.flag_hearing_impaired != 0 {
        disp |= disposition::HEARING_IMPAIRED;
    }
    if tr.flag_visual_impaired != 0 {
        disp |= disposition::VISUAL_IMPAIRED;
    }
    if let Some(original) = tr.flag_original {
        disp |= if original != 0 {
            disposition::ORIGINAL
        } else {
            disposition::DUB
        };
    }
    disp
}

impl InputFormat for MatroskaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "matroska,webm"
    }

    fn long_name(&self) -> &'static str {
        "Matroska"
    }

    /// `matroska_read_header()`.
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let data = Self::read_all(io)?;

        // ---- EBML header ----
        if data.len() < 4 || u32::from_be_bytes(data[0..4].try_into().unwrap()) != ID_EBML_HEADER {
            return Err(AVERROR_INVALIDDATA);
        }
        let (hdr_size, hn) = read_size(&data, 4)?;
        let body = 4 + hn;
        let hdr_end = Self::master_end(hdr_size, body, data.len());
        let mut ebml_version = 1u64;
        let mut max_size = 8u64;
        let mut id_length = 4u64;
        let mut doctype: Option<String> = None;
        let mut doctype_version = 1u64;
        let mut p = body;
        while p < hdr_end {
            let (id, size, _hl, ds) = Self::elem(&data, p)?;
            let elem_end = Self::master_end(size, ds, hdr_end);
            match id {
                // ebml_header[] maps EBMLReadVersion to `version` (default
                // EBML_VERSION = 1); EBMLVersion itself is EBML_NONE.
                ID_EBML_READ_VERSION => ebml_version = Self::uint(&data, ds, elem_end, 1),
                ID_EBML_VERSION => {}
                ID_EBML_MAX_SIZE_LENGTH => max_size = Self::uint(&data, ds, elem_end, 8),
                ID_EBML_MAX_ID_LENGTH => id_length = Self::uint(&data, ds, elem_end, 4),
                ID_DOCTYPE => {
                    doctype = Some(ebml_utf8(Self::payload(&data, ds, elem_end)));
                }
                ID_DOCTYPE_READ_VERSION => {
                    doctype_version = Self::uint(&data, ds, elem_end, 1);
                }
                _ => {} // DocTypeVersion is EBML_NONE
            }
            p = elem_end;
            if size < 0 {
                break;
            }
        }
        // ebml_header[] defaults DocType to "(none)", so a missing element is
        // not an error - it only fails the known-doctype check below.
        let doctype = doctype.unwrap_or_else(|| "(none)".to_string());
        if ebml_version > 1 || max_size > 8 || id_length > 4 || doctype_version > 3 {
            // avpriv_report_missing_feature -> AVERROR_PATCHWELCOME
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        // Unknown doctype: warning only (AV_EF_EXPLODE is not default).
        self.is_webm = doctype == "webm";

        // ---- Segment ----
        // matroska_read_header() resynchronises until it finds the Segment.
        let (sid, ssize, _shl, sds) = loop {
            if p >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let parsed = Self::elem(&data, p)?;
            if parsed.0 == ID_SEGMENT {
                break parsed;
            }
            p = Self::master_end(parsed.1, parsed.3, data.len()).max(parsed.3);
        };
        if sid != ID_SEGMENT {
            return Err(AVERROR_INVALIDDATA);
        }
        self.segment_start = sds;
        let seg_end = Self::master_end(ssize, sds, data.len());

        // Level-1 element scan. Upstream stops at the first Cluster and then
        // executes the SeekHead; we scan the whole segment (clusters are
        // skipped by size) and use the SeekHead for anything not seen.
        let mut seekhead: Vec<(u32, u64)> = Vec::new();
        let mut seen: Vec<u32> = Vec::new();
        let mut first_cluster_pos: Option<usize> = None;
        let mut q = sds;
        while q < seg_end {
            let (id, size, _hl, ds) = match Self::elem(&data, q) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, seg_end);
            match id {
                ID_INFO => {
                    self.parse_info(&data, ds, elem_end);
                    seen.push(id);
                }
                ID_TRACKS => {
                    self.parse_tracks(&data, ds, elem_end);
                    seen.push(id);
                }
                ID_CHAPTERS => {
                    self.parse_chapters(&data, ds, elem_end);
                    seen.push(id);
                }
                ID_ATTACHMENTS => {
                    self.parse_attachments(&data, ds, elem_end);
                    seen.push(id);
                }
                crate::tags::ID_TAGS => {
                    self.parse_tags(&data, ds, elem_end);
                    seen.push(id);
                }
                ID_CUES => {
                    Self::parse_cues(&mut self.cues, &data, ds, elem_end);
                    seen.push(id);
                }
                ID_SEEKHEAD => {
                    Self::parse_seekhead(&mut seekhead, &data, ds, elem_end);
                }
                ID_CLUSTER => {
                    if first_cluster_pos.is_none() {
                        first_cluster_pos = Some(q);
                    }
                }
                _ => {}
            }
            q = elem_end;
            if size < 0 {
                break;
            }
        }
        self.seekhead = seekhead.clone();
        self.first_cluster_pos = first_cluster_pos;
        // matroska_execute_seekhead(): parse referenced level-1 elements
        // that the linear scan did not reach.
        for &(id, pos) in &seekhead {
            if pos == u64::MAX || pos > i64::MAX as u64 {
                continue;
            }
            let abs = self.segment_start + pos as usize;
            if seen.contains(&id) || abs >= data.len() {
                continue;
            }
            let Ok((eid, esize, _ehl, eds)) = Self::elem(&data, abs) else {
                continue;
            };
            if eid != id {
                continue;
            }
            let eend = Self::master_end(esize, eds, data.len());
            match id {
                ID_INFO => self.parse_info(&data, eds, eend),
                ID_TRACKS => self.parse_tracks(&data, eds, eend),
                ID_CHAPTERS => self.parse_chapters(&data, eds, eend),
                ID_ATTACHMENTS => self.parse_attachments(&data, eds, eend),
                crate::tags::ID_TAGS => self.parse_tags(&data, eds, eend),
                ID_CUES => Self::parse_cues(&mut self.cues, &data, eds, eend),
                _ => continue,
            }
            seen.push(id);
        }
        self.data = data;
        // Packet reading starts at the Segment payload.
        self.pos = sds;

        // matroska_read_header() tail.
        if self.timestamp_scale_ns == 0 {
            self.timestamp_scale_ns = 1_000_000;
        }
        if self.duration.is_nan()
            || self.duration < 0.0
            || self.duration >= i64::MAX as f64 / self.timestamp_scale_ns as f64
        {
            self.duration = 0.0;
        }
        if self.duration != 0.0 {
            ctx.duration = (self.duration * self.timestamp_scale_ns as f64 * 1000.0
                / 1_000_000.0) as i64;
        }
        av_dict_set(&mut ctx.metadata, Some("title"), self.title.as_deref(), 0);
        av_dict_set(&mut ctx.metadata, Some("encoder"), self.muxingapp.as_deref(), 0);
        if self.date_utc.len() == 8 {
            let date_utc = i64::from_be_bytes(self.date_utc[..8].try_into().unwrap());
            // matroska_metadata_creation_time(): ns since 2001-01-01 ->
            // us since the epoch, then ff_dict_set_timestamp().
            dict_set_timestamp(
                &mut ctx.metadata,
                "creation_time",
                date_utc / 1000 + 978_307_200_000_000,
            );
        }
        self.build_streams(ctx)?;

        // Attachments become streams after Tracks.
        self.attachment_streams.clear();
        let mut queued_pics: Vec<AVPacket> = Vec::new();
        for a in &self.attachments {
            let (Some(filename), Some(mime)) = (a.filename.as_deref(), a.mime.as_deref()) else {
                continue; // "incomplete attachment"
            };
            if a.bin.is_empty() {
                continue;
            }
            let st = ctx.new_stream();
            list_set(&mut st.metadata, "filename", Some(filename));
            list_set(&mut st.metadata, "mimetype", Some(mime));
            if let Some(desc) = a.description.as_deref() {
                list_set(&mut st.metadata, "title", Some(desc));
            }
            st.codecpar.codec_id =
                attachments::codec_id_from_mime(mime, attachments::MKV_IMAGE_MIME_TAGS);
            let idx = st.index as usize;
            self.attachment_streams.push((a.uid, idx));
            if st.codecpar.codec_id != AV_CODEC_ID_NONE {
                // ff_add_attached_pic(): video stream with the picture packet.
                attachments::add_attached_pic(st, &a.bin);
                if let Some(pic) = st.attached_pic.clone() {
                    queued_pics.push(pic);
                }
            } else {
                st.codecpar.codec_type = AVMEDIA_TYPE_ATTACHMENT;
                st.codecpar.extradata = a.bin.clone();
                st.codecpar.codec_id =
                    attachments::codec_id_from_mime(mime, attachments::MKV_MIME_TAGS);
            }
        }
        // avformat_queue_attached_pictures(): pictures before demuxed packets.
        for pic in queued_pics {
            self.pending.push_back(pic);
        }

        // Chapters (max_start increasing filter).
        self.materialize_chapters(ctx);
        self.convert_tags(ctx);

        ctx.format_name = if self.is_webm {
            "webm"
        } else {
            "matroska,webm"
        }
        .to_string();
        ctx.format_long_name = "Matroska".to_string();
        ctx.start_time = 0;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if let Some(p) = self.pending.pop_front() {
            return Ok(self.deliver_packet(p));
        }
        if self.done {
            return Err(AVERROR_EOF);
        }
        let data = std::mem::take(&mut self.data);
        let res = self.read_packet_inner(ctx, &data);
        self.data = data;
        res
    }

    /// `matroska_read_seek()`: seek the linear parser to the Cluster of the
    /// last CuePoint at or before the target timestamp. `ts` is in
    /// AV_TIME_BASE units (the trait has no stream_index), or an absolute
    /// byte position when `by_bytes` is set. On failure `-1` is returned so
    /// the caller can fall back to generic seeking, exactly like upstream's
    /// hackish error path.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        self.pending.clear();
        if by_bytes {
            self.pos = ts.max(0) as usize;
            // matroska_read_packet() resynchronises from the byte position.
            self.resync = true;
            self.done = false;
            return Ok(());
        }
        if self.cues.is_empty() {
            return Err(-1);
        }
        // Pick the first track with a stream (upstream uses stream_index).
        let Some((track_idx, stream_idx)) = self
            .tracks
            .iter()
            .enumerate()
            .find_map(|(i, t)| t.stream_index.map(|s| (i, s)))
        else {
            return Err(-1);
        };
        let track_num = self.tracks[track_idx].track_number as u64;
        let Some(st) = ctx.streams.get(stream_idx) else {
            return Err(-1);
        };
        let timestamp = rustmpeg_util::av_rescale_q(
            ts,
            AVRational::new(1, 1_000_000),
            st.time_base,
        );
        let mut best: Option<(u64, u64)> = None;
        for cue in &self.cues {
            if (cue.time as i64) > timestamp {
                continue;
            }
            for &(track, pos) in &cue.positions {
                if track == track_num {
                    best = Some((cue.time, pos));
                }
            }
        }
        let Some((cue_time, cluster_pos)) = best else {
            return Err(-1);
        };
        self.pos = self.segment_start + cluster_pos as usize;
        self.done = false;
        // matroska_read_seek(): skip to the index entry timestamp and stop
        // at the first key frame.
        self.skip_to_keyframe = true;
        self.skip_to_timecode = cue_time as i64;
        for t in &mut self.tracks {
            t.end_timecode = 0;
        }
        Ok(())
    }
}

/// The `webm_dash_manifest` demuxer mode of `matroskadec.c`: the same
/// Matroska header parsing plus the DASH metadata written to stream 0.
impl MatroskaDemuxer {
    /// `matroska_add_index_entries()` restricted to stream 0: the CuePoint
    /// positions for the track backing stream 0, as `AVIndexEntry` values.
    fn webm_dash_manifest_index_entries(&self) -> Vec<AVIndexEntry> {
        let mut entries: Vec<AVIndexEntry> = Vec::new();
        let Some(track_num) = self
            .tracks
            .iter()
            .find(|t| t.stream_index == Some(0))
            .map(|t| t.track_number as u64)
        else {
            return entries;
        };
        if self.cues.len() < 2 {
            return entries;
        }
        if self.cues[1].time as f64 > 1e14 / self.timestamp_scale_ns as f64 {
            return entries;
        }
        let mut nb_entries: i32 = 0;
        let mut allocated_size: u32 = 0;
        for cue in &self.cues {
            for &(track, pos) in &cue.positions {
                if track != track_num {
                    continue;
                }
                let abs_pos = (pos + self.segment_start as u64) as i64;
                ff_add_index_entry(
                    &mut entries,
                    &mut nb_entries,
                    &mut allocated_size,
                    abs_pos,
                    cue.time as i64,
                    0,
                    0,
                    AVINDEX_KEYFRAME,
                );
            }
        }
        entries.truncate(nb_entries.max(0) as usize);
        entries
    }

    /// `get_cue_desc()`: find the index entry range containing `ts` (ns).
    fn get_cue_desc(&self, entries: &[AVIndexEntry], ts: i64, cues_start: i64) -> CueDesc {
        const INVALID: CueDesc = CueDesc {
            start_time_ns: -1,
            end_time_ns: -1,
            start_offset: -1,
            end_offset: -1,
        };
        let time_scale = self.timestamp_scale_ns;
        let duration_ns = (self.duration * time_scale as f64) as i64;
        if ts >= duration_ns || entries.is_empty() {
            return INVALID;
        }
        let nb = entries.len();
        let mut i = 1usize;
        while i < nb {
            if entries[i - 1].timestamp.wrapping_mul(time_scale) <= ts
                && entries[i].timestamp.wrapping_mul(time_scale) > ts
            {
                break;
            }
            i += 1;
        }
        i -= 1;
        if entries[i].timestamp as f64 > self.duration {
            return INVALID;
        }
        let end_pos = if i != nb - 1 {
            entries[i + 1].pos
        } else {
            cues_start
        };
        if entries[i].pos < self.segment_start as i64 || end_pos < self.segment_start as i64 {
            return INVALID;
        }
        let start_time_ns = entries[i].timestamp.wrapping_mul(time_scale);
        let start_offset = entries[i].pos - self.segment_start as i64;
        let (end_time_ns, end_offset) = if i != nb - 1 {
            (
                entries[i + 1].timestamp.wrapping_mul(time_scale),
                entries[i + 1].pos - self.segment_start as i64,
            )
        } else {
            (
                (self.duration * time_scale as f64) as i64,
                cues_start - self.segment_start as i64,
            )
        };
        if end_time_ns < start_time_ns
            || (end_time_ns as u64).wrapping_sub(start_time_ns as u64) > i64::MAX as u64
        {
            return INVALID;
        }
        CueDesc {
            start_time_ns,
            end_time_ns,
            start_offset,
            end_offset,
        }
    }

    /// `webm_clusters_start_with_keyframe()`.
    fn webm_clusters_start_with_keyframe(
        &mut self,
        ctx: &AVFormatContext,
        entries: &[AVIndexEntry],
    ) -> i32 {
        if entries.is_empty() {
            return 0;
        }
        let index = ff_index_search_timestamp(entries, entries.len() as i32, 0, 0);
        if index < 0 {
            return 0;
        }
        let mut cluster_pos = entries[index as usize].pos;
        let mut rv = 1;
        let data = std::mem::take(&mut self.data);
        loop {
            if cluster_pos < 0 || cluster_pos as usize >= data.len() {
                break;
            }
            let Ok((cluster_id, id_len)) = read_id(&data, cluster_pos as usize) else {
                break;
            };
            if cluster_id != ID_CLUSTER {
                break;
            }
            let Ok((cluster_length, len_len)) = read_size(&data, cluster_pos as usize + id_len)
            else {
                break;
            };
            if cluster_length < 0 {
                break;
            }
            let ds = cluster_pos as usize + id_len + len_len;
            let end = Self::master_end(cluster_length, ds, data.len());
            self.pending.clear();
            if self.parse_cluster(ctx, &data, ds, end, false).is_err()
                || self.pending.is_empty()
            {
                break;
            }
            // 4 + read is the length of the cluster id and the cluster length field.
            cluster_pos += 4 + len_len as i64 + cluster_length;
            let key = self
                .pending
                .front()
                .is_some_and(|pkt| pkt.flags & rustmpeg_util::pkt_flag::KEY != 0);
            if !key {
                rv = 0;
                break;
            }
        }
        self.data = data;
        rv
    }

    /// `buffer_size_after_time_downloaded()`.
    #[allow(clippy::too_many_arguments)]
    fn buffer_size_after_time_downloaded(
        &self,
        entries: &[AVIndexEntry],
        time_ns: i64,
        search_sec: f64,
        bps: i64,
        min_buffer: f64,
        buffer: &mut f64,
        sec_to_download: &mut f64,
        cues_start: i64,
    ) -> i32 {
        let nano_seconds_per_second = 1_000_000_000.0f64;
        let time_sec = time_ns as f64 / nano_seconds_per_second;
        let mut rv = 0;
        let time_to_search_ns = (search_sec * nano_seconds_per_second) as i64;
        let end_time_ns = time_ns + time_to_search_ns;
        let mut sec_downloaded = 0.0f64;
        let mut desc_curr = self.get_cue_desc(entries, time_ns, cues_start);
        if desc_curr.start_time_ns == -1 {
            return -1;
        }
        *sec_to_download = 0.0;

        // Check for non cue start time.
        if time_ns > desc_curr.start_time_ns {
            let cue_nano = desc_curr.end_time_ns - time_ns;
            let percent = cue_nano as f64
                / (desc_curr.end_time_ns - desc_curr.start_time_ns) as f64;
            let cue_bytes = (desc_curr.end_offset - desc_curr.start_offset) as f64 * percent;
            let time_to_download = (cue_bytes * 8.0) / bps as f64;

            sec_downloaded += (cue_nano as f64 / nano_seconds_per_second) - time_to_download;
            *sec_to_download += time_to_download;

            // Check if the search ends within the first cue.
            if desc_curr.end_time_ns >= end_time_ns {
                let desc_end_time_sec = desc_curr.end_time_ns as f64 / nano_seconds_per_second;
                let percent_to_sub = search_sec / (desc_end_time_sec - time_sec);
                sec_downloaded = percent_to_sub * sec_downloaded;
                *sec_to_download = percent_to_sub * *sec_to_download;
            }

            if (sec_downloaded + *buffer) <= min_buffer {
                return 1;
            }

            // Get the next Cue.
            desc_curr = self.get_cue_desc(entries, desc_curr.end_time_ns, cues_start);
        }

        while desc_curr.start_time_ns != -1 {
            let desc_bytes = desc_curr.end_offset - desc_curr.start_offset;
            let desc_ns = desc_curr.end_time_ns - desc_curr.start_time_ns;
            let desc_sec = desc_ns as f64 / nano_seconds_per_second;
            let bits = desc_bytes as f64 * 8.0;
            let time_to_download = bits / bps as f64;

            sec_downloaded += desc_sec - time_to_download;
            *sec_to_download += time_to_download;

            if desc_curr.end_time_ns >= end_time_ns {
                let desc_end_time_sec = desc_curr.end_time_ns as f64 / nano_seconds_per_second;
                let percent_to_sub = search_sec / (desc_end_time_sec - time_sec);
                sec_downloaded = percent_to_sub * sec_downloaded;
                *sec_to_download = percent_to_sub * *sec_to_download;

                if (sec_downloaded + *buffer) <= min_buffer {
                    rv = 1;
                }
                break;
            }

            if (sec_downloaded + *buffer) <= min_buffer {
                rv = 1;
                break;
            }

            desc_curr = self.get_cue_desc(entries, desc_curr.end_time_ns, cues_start);
        }
        *buffer += sec_downloaded;
        rv
    }

    /// `webm_dash_manifest_compute_bandwidth()`: returns -1 on error.
    fn webm_dash_manifest_compute_bandwidth(
        &self,
        entries: &[AVIndexEntry],
        cues_start: i64,
    ) -> i64 {
        let mut bandwidth = 0.0f64;
        let nano_seconds_per_second = 1_000_000_000.0f64;
        for entry in entries {
            let prebuffer_ns: i64 = 1_000_000_000;
            let time_ns = entry.timestamp.wrapping_mul(self.timestamp_scale_ns);
            let mut prebuffer_bytes = 0.0f64;
            let mut temp_prebuffer_ns = prebuffer_ns;
            let desc_beg = self.get_cue_desc(entries, time_ns, cues_start);
            let mut desc_end = desc_beg;

            if time_ns > i64::MAX - prebuffer_ns {
                return -1;
            }
            let prebuffered_ns = time_ns + prebuffer_ns;

            // Figure out how much data we have downloaded for the prebuffer.
            while desc_end.start_time_ns != -1 && desc_end.end_time_ns < prebuffered_ns {
                prebuffer_bytes += (desc_end.end_offset - desc_end.start_offset) as f64;
                temp_prebuffer_ns -= desc_end.end_time_ns - desc_end.start_time_ns;
                desc_end = self.get_cue_desc(entries, desc_end.end_time_ns, cues_start);
            }
            let mut bits_per_second: f64;
            if desc_end.start_time_ns == -1 {
                // The prebuffer is larger than the duration.
                if self.duration * self.timestamp_scale_ns as f64 >= prebuffered_ns as f64 {
                    return -1;
                }
                bits_per_second = 0.0;
            } else {
                // The prebuffer ends in the last Cue. Estimate how much data was
                // prebuffered.
                let pre_bytes = desc_end.end_offset - desc_end.start_offset;
                if desc_end.end_time_ns <= desc_end.start_time_ns
                    || (desc_end.end_time_ns as u64)
                        .wrapping_sub(desc_end.start_time_ns as u64)
                        > i64::MAX as u64
                {
                    return -1;
                }
                let pre_ns = desc_end.end_time_ns - desc_end.start_time_ns;
                let pre_sec = pre_ns as f64 / nano_seconds_per_second;
                prebuffer_bytes += pre_bytes as f64
                    * ((temp_prebuffer_ns as f64 / nano_seconds_per_second) / pre_sec);

                let prebuffer = prebuffer_ns as f64 / nano_seconds_per_second;

                // Set this to 0.0 in case our prebuffer buffers the entire video.
                bits_per_second = 0.0;
                loop {
                    let desc_bytes = desc_end.end_offset - desc_beg.start_offset;
                    if desc_bytes <= 0 || desc_bytes > i64::MAX / 8 {
                        return -1;
                    }
                    if desc_end.end_time_ns <= desc_beg.start_time_ns
                        || (desc_end.end_time_ns as u64)
                            .wrapping_sub(desc_beg.start_time_ns as u64)
                            > i64::MAX as u64
                    {
                        return -1;
                    }

                    let desc_ns = desc_end.end_time_ns - desc_beg.start_time_ns;
                    let desc_sec = desc_ns as f64 / nano_seconds_per_second;
                    let calc_bits_per_second = (desc_bytes * 8) as f64 / desc_sec;

                    // Drop the bps by the percentage of bytes buffered.
                    let percent = (desc_bytes as f64 - prebuffer_bytes) / desc_bytes as f64;
                    let mod_bits_per_second = calc_bits_per_second * percent;

                    if prebuffer < desc_sec {
                        let search_sec = (self.duration * self.timestamp_scale_ns as f64)
                            / nano_seconds_per_second;

                        // Add 1 so the bits per second should be a little bit greater than file
                        // datarate.
                        let bps = mod_bits_per_second as i64 + 1;
                        let min_buffer = 0.0;
                        let mut buffer = prebuffer;
                        let mut sec_to_download = 0.0;
                        let rv = self.buffer_size_after_time_downloaded(
                            entries,
                            prebuffered_ns,
                            search_sec,
                            bps,
                            min_buffer,
                            &mut buffer,
                            &mut sec_to_download,
                            cues_start,
                        );
                        if rv < 0 {
                            return -1;
                        } else if rv == 0 {
                            bits_per_second = bps as f64;
                            break;
                        }
                    }

                    desc_end = self.get_cue_desc(entries, desc_end.end_time_ns, cues_start);
                    if desc_end.start_time_ns == -1 {
                        break;
                    }
                }
            }
            if bandwidth < bits_per_second {
                bandwidth = bits_per_second;
            }
        }
        bandwidth as i64
    }

    /// `webm_dash_manifest_cues()`.
    fn webm_dash_manifest_cues(
        &mut self,
        ctx: &mut AVFormatContext,
        init_range: i64,
    ) -> Result<(), i32> {
        const CUES_START: &str = "webm_dash_manifest_cues_start";
        const CUES_END: &str = "webm_dash_manifest_cues_end";
        const INITIALIZATION_RANGE: &str = "webm_dash_manifest_initialization_range";
        const BANDWIDTH: &str = "webm_dash_manifest_bandwidth";
        const CLUSTER_KEYFRAME: &str = "webm_dash_manifest_cluster_keyframe";
        const CUE_TIMESTAMPS: &str = "webm_dash_manifest_cue_timestamps";

        let Some(&(_, cues_pos)) = self.seekhead.iter().find(|(id, _)| *id == ID_CUES) else {
            return Err(-1);
        };
        let cues_start = cues_pos as i64 + self.segment_start as i64;
        if cues_start < 0 || cues_start as usize >= self.data.len() {
            // avio_seek() fails: cues_end stays -1, so the function returns -1.
            return Err(-1);
        }
        let (cues_id, cues_size, _hl, cues_ds) = match Self::elem(&self.data, cues_start as usize)
        {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if cues_id != ID_CUES {
            return Err(AVERROR_INVALIDDATA);
        }
        // cues_end is inclusive: cues_start + 4 + length-size + cues_length - 1.
        let cues_payload_end = Self::master_end(cues_size, cues_ds, self.data.len());
        let cues_end = cues_payload_end as i64 - 1;

        // parse the cues
        let entries = self.webm_dash_manifest_index_entries();
        if entries.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        list_set(&mut ctx.streams[0].metadata, CUES_START, Some(&cues_start.to_string()));
        list_set(&mut ctx.streams[0].metadata, CUES_END, Some(&cues_end.to_string()));

        // if the file has cues at the start, fix up the init range so that
        // it does not include it
        if cues_start <= init_range {
            list_set(
                &mut ctx.streams[0].metadata,
                INITIALIZATION_RANGE,
                Some(&(cues_start - 1).to_string()),
            );
        }

        // bandwidth
        let bandwidth = self.webm_dash_manifest_compute_bandwidth(&entries, cues_start);
        if bandwidth < 0 {
            return Err(-1);
        }
        list_set(
            &mut ctx.streams[0].metadata,
            BANDWIDTH,
            Some(&bandwidth.to_string()),
        );

        // check if all clusters start with key frames
        let cluster_keyframe = self.webm_clusters_start_with_keyframe(ctx, &entries);
        list_set(
            &mut ctx.streams[0].metadata,
            CLUSTER_KEYFRAME,
            Some(&cluster_keyframe.to_string()),
        );

        // Store cue point timestamps as a comma separated list
        // for checking subsegment alignment in the muxer.
        let mut timestamps = String::new();
        for e in &entries {
            timestamps.push_str(&e.timestamp.to_string());
            timestamps.push(',');
        }
        timestamps.pop();
        list_set(
            &mut ctx.streams[0].metadata,
            CUE_TIMESTAMPS,
            Some(&timestamps),
        );
        Ok(())
    }

    /// `webm_dash_manifest_read_header()`: `matroska_read_header()` plus the
    /// DASH metadata on stream 0.
    pub fn webm_dash_manifest_read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        is_live: bool,
        bandwidth_opt: i32,
    ) -> Result<(), i32> {
        const DURATION: &str = "webm_dash_manifest_duration";
        const INITIALIZATION_RANGE: &str = "webm_dash_manifest_initialization_range";
        const FILENAME: &str = "webm_dash_manifest_file_name";
        const TRACK_NUMBER: &str = "webm_dash_manifest_track_number";
        const BANDWIDTH: &str = "webm_dash_manifest_bandwidth";

        <Self as InputFormat>::read_header(self, ctx, io)?;
        if self.tracks.is_empty() || ctx.streams.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut init_range = 0i64;
        if !is_live {
            let duration_str = format_g(self.duration);
            list_set(&mut ctx.streams[0].metadata, DURATION, Some(&duration_str));

            // initialization range; 5 is the offset of Cluster ID.
            init_range = match self.first_cluster_pos {
                Some(p) => p as i64 - 1,
                None => self.data.len() as i64 - 5,
            };
            list_set(
                &mut ctx.streams[0].metadata,
                INITIALIZATION_RANGE,
                Some(&init_range.to_string()),
            );
        }

        // basename of the file
        let filename = ctx
            .url
            .rsplit_once('/')
            .map(|(_, base)| base.to_string())
            .unwrap_or_else(|| ctx.url.clone());
        list_set(&mut ctx.streams[0].metadata, FILENAME, Some(&filename));

        // track number
        let track_number = self.tracks[0].track_number.to_string();
        list_set(&mut ctx.streams[0].metadata, TRACK_NUMBER, Some(&track_number));

        // parse the cues and populate Cue related fields
        if !is_live {
            self.webm_dash_manifest_cues(ctx, init_range)?;
        }

        // use the bandwidth from the command line if it was provided
        if bandwidth_opt > 0 {
            list_set(
                &mut ctx.streams[0].metadata,
                BANDWIDTH,
                Some(&bandwidth_opt.to_string()),
            );
        }
        Ok(())
    }
}

fn pix_fmt_from_fourcc(fcc: &[u8; 4]) -> i32 {
    match fcc {
        b"I420" | b"IYUV" | b"YV12" => rustmpeg_util::AV_PIX_FMT_YUV420P,
        b"NV12" => rustmpeg_util::AV_PIX_FMT_NV12,
        b"RGB " => rustmpeg_util::AV_PIX_FMT_RGB24,
        b"BGR " => rustmpeg_util::AV_PIX_FMT_BGR24,
        b"Y800" => rustmpeg_util::AV_PIX_FMT_GRAY8,
        _ => rustmpeg_util::AV_PIX_FMT_YUV420P,
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn probe_matroska_magic() {
        // EBML header bytes from oracle av.mkv start
        let hdr = [0x1Au8, 0x45, 0xDF, 0xA3, 0x9B, 0x42, 0x86, 0x81, 0x01, 0x42, 0xF7, 0x81, 0x01, 0x42, 0xF2, 0x81, 0x04, 0x42, 0xF3, 0x81, 0x08, 0x42, 0x82, 0x88, b'm', b'a', b't', b'r', b'o', b's', b'k', b'a'];
        assert!(MatroskaDemuxer::probe_bytes(&hdr) >= 50);
        assert_eq!(MatroskaDemuxer::probe_bytes(b"not ebml at all"), 0);
    }

    #[test]
    fn timebase_reduction() {
        assert_eq!(stream_timebase(1_000_000.0), AVRational::new(1, 1000));
        assert_eq!(stream_timebase(1000.0), AVRational::new(1, 1_000_000));
    }

    fn chapter(start: u64, uid: u64, title: Option<&str>) -> ChapterEntry {
        ChapterEntry {
            start,
            end: start + 10,
            uid,
            title: title.map(str::to_string),
        }
    }

    #[test]
    fn materialize_chapters_keeps_increasing_starts_only() {
        let mut d = MatroskaDemuxer::new();
        d.chapters = vec![
            chapter(0, 1, Some("zero")),
            // max_start is still 0 after a chapter at 0, so another one at 0
            // is *also* accepted (upstream `max_start == 0` trap).
            chapter(0, 2, Some("zero2")),
            chapter(500, 3, None),
            // same start as the previous chapter: dropped
            chapter(500, 4, Some("dup")),
            // out of order: dropped
            chapter(400, 5, Some("back")),
            // uid 0: dropped
            chapter(600, 0, Some("noid")),
            // start == AV_NOPTS_VALUE: dropped
            ChapterEntry {
                start: AV_NOPTS_VALUE as u64,
                end: AV_NOPTS_VALUE as u64,
                uid: 9,
                title: None,
            },
            chapter(700, 6, Some("last")),
        ];
        let mut ctx = AVFormatContext::new("chapters.mkv");
        d.materialize_chapters(&mut ctx);
        let ids: Vec<i64> = ctx.chapters.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec![1, 2, 3, 6]);
        assert_eq!(ctx.chapters[0].metadata, vec![("title".to_string(), "zero".to_string())]);
        assert!(ctx.chapters[2].metadata.is_empty());
        assert_eq!(ctx.chapters[3].start, 700);
        assert_eq!(ctx.chapters[0].time_base, AVRational::new(1, 1_000_000_000));
    }

    #[test]
    fn avpriv_new_chapter_dedups_and_validates() {
        let mut chapters: Vec<AVChapter> = Vec::new();
        let mut monotonic = false;
        let tb = AVRational::new(1, 1000);
        add_chapter(&mut chapters, &mut monotonic, 5, tb, 0, 100, Some("a"));
        add_chapter(&mut chapters, &mut monotonic, 6, tb, 50, 200, Some("b"));
        assert!(monotonic);
        // ids go backwards: monotonic turns off, id 6 is still found later
        add_chapter(&mut chapters, &mut monotonic, 4, tb, 300, 400, None);
        assert!(!monotonic);
        add_chapter(&mut chapters, &mut monotonic, 6, tb, 70, 210, Some("b2"));
        assert_eq!(chapters.len(), 3);
        assert_eq!(chapters[1].start, 70);
        assert_eq!(chapters[1].metadata, vec![("title".to_string(), "b2".to_string())]);
        // end before start: rejected
        add_chapter(&mut chapters, &mut monotonic, 9, tb, 500, 450, Some("bad"));
        assert_eq!(chapters.len(), 3);
        // None title removes it
        add_chapter(&mut chapters, &mut monotonic, 7, tb, 500, 600, Some("c"));
        add_chapter(&mut chapters, &mut monotonic, 7, tb, 500, 600, None);
        assert!(chapters[3].metadata.is_empty());
    }

    #[test]
    fn ebml_utf8_stops_at_embedded_nul() {
        assert_eq!(ebml_utf8(b"Intro"), "Intro");
        assert_eq!(ebml_utf8(b"Main\0Part"), "Main");
        assert_eq!(ebml_utf8(b""), "");
    }

    // ------------------------------------------------ EBML numbers & lacing

    #[test]
    fn ebml_num_and_signed_vint() {
        // 1-byte value: marker masked off.
        assert_eq!(MatroskaDemuxer::ebml_num(&[0x81], 0, 8).unwrap(), (1, 1));
        assert_eq!(MatroskaDemuxer::ebml_num(&[0xFF], 0, 8).unwrap(), (127, 1));
        // 2-byte: 0x40 0x05 -> 5.
        assert_eq!(MatroskaDemuxer::ebml_num(&[0x40, 0x05], 0, 8).unwrap(), (5, 2));
        // max_size bounds the length.
        assert_eq!(
            MatroskaDemuxer::ebml_num(&[0x40, 0x05], 0, 1),
            Err(AVERROR_INVALIDDATA)
        );
        // matroska_ebmlnum_sint: unum - ((1 << (7*len - 1)) - 1).
        assert_eq!(MatroskaDemuxer::ebml_sint(&[0xBF], 0).unwrap(), (0, 1));
        assert_eq!(MatroskaDemuxer::ebml_sint(&[0x80], 0).unwrap(), (-63, 1));
        assert_eq!(MatroskaDemuxer::ebml_sint(&[0xC0], 0).unwrap(), (1, 1));
        assert_eq!(MatroskaDemuxer::ebml_sint(&[0x40, 0x00], 0).unwrap(), (-8191, 2));
    }

    #[test]
    fn lacing_xiph() {
        // 3 laces: sizes 2, 3, then the remainder.
        let data = [0x02, 0x02, 0x03, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        let (off, sizes) = MatroskaDemuxer::parse_laces(&data, data.len(), 1).unwrap();
        assert_eq!(off, 3);
        assert_eq!(sizes, vec![2, 3, 4]);
    }

    #[test]
    fn lacing_fixed() {
        let data = [0x01, 1, 2, 3, 4];
        let (off, sizes) = MatroskaDemuxer::parse_laces(&data, data.len(), 2).unwrap();
        assert_eq!(off, 1);
        assert_eq!(sizes, vec![2, 2]);
        // size not divisible by the lace count: invalid.
        let data = [0x02, 1, 2, 3, 4];
        assert_eq!(
            MatroskaDemuxer::parse_laces(&data, data.len(), 2),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn lacing_ebml() {
        // 3 laces: first size 0x83 -> 3, then a signed vint 0xC0 -> +1,
        // so the second lace is 4 and the last one takes the remainder.
        let data = [0x02, 0x83, 0xC0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (off, sizes) = MatroskaDemuxer::parse_laces(&data, data.len(), 3).unwrap();
        assert_eq!(off, 3);
        assert_eq!(sizes, vec![3, 4, 2]);
        // Sum of declared lace sizes exceeds the payload: invalid.
        let data = [0x02, 0x83, 0xC0, 1, 2, 3, 4, 5, 6];
        assert_eq!(
            MatroskaDemuxer::parse_laces(&data, data.len(), 3),
            Err(AVERROR_INVALIDDATA)
        );
    }

    // ------------------------------------------------ synthetic MKV files

    fn ebml_elem(id: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        crate::ebml::write_id(&mut out, id);
        crate::ebml::write_size_min(&mut out, payload.len() as u64);
        out.extend_from_slice(payload);
        out
    }

    fn ebml_uint(id: u32, v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        crate::ebml::write_id(&mut out, id);
        let width = ((64 - v.leading_zeros() as usize) + 7) / 8;
        let width = width.max(1);
        crate::ebml::write_size_min(&mut out, width as u64);
        crate::ebml::write_uint(&mut out, v, width);
        out
    }

    fn ebml_float(id: u32, v: f64) -> Vec<u8> {
        ebml_elem(id, &v.to_bits().to_be_bytes())
    }

    fn cat(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.iter().flatten().copied().collect()
    }

    fn audio_track(number: u64, codec: &str, extra: &[u8]) -> Vec<u8> {
        let audio = cat(&[
            ebml_float(0xB5, 8000.0),
            ebml_uint(0x9F, 1),
        ]);
        cat(&[
            ebml_uint(0xD7, number),
            ebml_uint(0x73C5, number),
            ebml_uint(0x83, 2),
            ebml_elem(0x86, codec.as_bytes()),
            ebml_elem(0xE1, &audio),
            extra.to_vec(),
        ])
    }

    fn simple_block(track: u8, rel: i16, flags: u8, body: &[u8]) -> Vec<u8> {
        let mut b = vec![0x80 | track];
        b.extend_from_slice(&rel.to_be_bytes());
        b.push(flags);
        b.extend_from_slice(body);
        ebml_elem(ID_SIMPLEBLOCK, &b)
    }

    /// Minimal Matroska file: Info + Tracks + Clusters + optional Cues.
    /// `clusters` are the children of each Cluster element; `cues` holds
    /// (time, track number, cluster index).
    fn build_mkv(
        track_children: &[u8],
        clusters: &[Vec<u8>],
        cues: &[(u64, u64, usize)],
    ) -> Vec<u8> {
        let info = ebml_elem(ID_INFO, &ebml_uint(0x2AD7B1, 1_000_000));
        let tracks = ebml_elem(ID_TRACKS, &ebml_elem(0xAE, track_children));
        let cluster_elems: Vec<Vec<u8>> = clusters
            .iter()
            .map(|c| ebml_elem(ID_CLUSTER, c))
            .collect();
        let pre = info.len() + tracks.len();
        let mut offsets = Vec::new();
        let mut off = pre;
        for c in &cluster_elems {
            offsets.push(off);
            off += c.len();
        }
        let mut cues_payload = Vec::new();
        for &(time, track, ci) in cues {
            // CueClusterPosition is relative to the Segment payload start.
            let pos = offsets[ci] as u64;
            let ctp = cat(&[
                ebml_uint(0xF7, track),
                ebml_uint(0xF1, pos),
            ]);
            cues_payload.extend(ebml_elem(
                ID_POINT_ENTRY,
                &cat(&[ebml_uint(0xB3, time), ebml_elem(0xB7, &ctp)]),
            ));
        }
        let cues_elem = if cues.is_empty() {
            Vec::new()
        } else {
            ebml_elem(ID_CUES, &cues_payload)
        };
        let mut content = cat(&[info, tracks]);
        for c in &cluster_elems {
            content.extend_from_slice(c);
        }
        content.extend_from_slice(&cues_elem);

        let hdr = ebml_elem(
            ID_EBML_HEADER,
            &cat(&[
                ebml_uint(0x4286, 1),
                ebml_uint(0x42F7, 1),
                ebml_uint(0x42F2, 4),
                ebml_uint(0x42F3, 8),
                ebml_elem(0x4282, b"matroska"),
                ebml_uint(0x4287, 4),
                ebml_uint(0x4285, 2),
            ]),
        );
        let mut out = hdr;
        crate::ebml::write_id(&mut out, ID_SEGMENT);
        crate::ebml::write_size_width(&mut out, content.len() as u64, 8);
        out.extend_from_slice(&content);
        out
    }

    fn demux_all(bytes: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
        let mut demux = MatroskaDemuxer::new();
        let mut ctx = AVFormatContext::new("synthetic.mkv");
        let mut io = MemoryIo::from_slice(bytes);
        demux.read_header(&mut ctx, &mut io).expect("read_header");
        let mut packets = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        (ctx, packets)
    }

    #[test]
    fn laced_block_splits_into_frames() {
        // Xiph lacing: 3 frames of 2, 3 and 4 bytes.
        let body = [0x02, 0x02, 0x03, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x02, &body)]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &[]), &[cluster], &[]);
        let (_ctx, packets) = demux_all(&file);
        assert_eq!(packets.len(), 3);
        assert_eq!(packets[0].data(), &[1, 1]);
        assert_eq!(packets[1].data(), &[2, 2, 2]);
        assert_eq!(packets[2].data(), &[3, 3, 3, 3]);
        // No DefaultDuration: every lace has duration 0.
        assert!(packets.iter().all(|p| p.duration == 0));
        // PTS stays NOPTS when the lace duration is 0 (upstream advances
        // timecode only when lace_duration is nonzero).
        assert_eq!(packets[0].pts, 0);
        assert_eq!(
            packets[1].pts,
            AV_NOPTS_VALUE,
            "timecode becomes NOPTS after a zero-duration lace"
        );
    }

    #[test]
    fn default_duration_gives_lace_durations() {
        // DefaultDuration 10 ms at 8 kHz -> 80 ticks per frame.
        let extra = ebml_uint(0x23E383, 10_000_000);
        let body = [0x01, 1, 2];
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x04, &body)]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &extra), &[cluster], &[]);
        let (_ctx, packets) = demux_all(&file);
        assert_eq!(packets.len(), 2);
        // av_rescale_q(10ms, 1/1e9, 1/1000): st tb is 1/1000, so 10.
        assert_eq!(packets[0].duration, 10);
        assert_eq!(packets[1].duration, 10);
        assert_eq!(packets[0].pts, 0);
        assert_eq!(packets[1].pts, 10);
    }


    fn subtitle_track(number: u64, codec: &str) -> Vec<u8> {
        cat(&[
            ebml_uint(0xD7, number),
            ebml_uint(0x73C5, number),
            ebml_uint(0x83, 0x11),
            ebml_elem(0x86, codec.as_bytes()),
        ])
    }

    fn audio_track_rate(number: u64, codec: &str, rate: f64, extra: &[u8]) -> Vec<u8> {        let audio = cat(&[ebml_float(0xB5, rate), ebml_uint(0x9F, 1)]);
        cat(&[
            ebml_uint(0xD7, number),
            ebml_uint(0x73C5, number),
            ebml_uint(0x83, 2),
            ebml_elem(0x86, codec.as_bytes()),
            ebml_elem(0xE1, &audio),
            extra.to_vec(),
        ])
    }

    #[test]
    fn blockgroup_duration_and_discard_padding() {
        let block = ebml_elem(ID_BLOCK, &[0x81, 0, 0, 0, 1, 2, 3]);
        let duration = ebml_uint(ID_BLOCK_DURATION, 123);
        // DiscardPadding is EBML_SINT: a plain big-endian two's-complement
        // payload, -63 ns (0xC1).
        let dp = ebml_elem(ID_DISCARD_PADDING, &[0xC1]);
        let group = cat(&[block, duration, dp]);
        let cluster = cat(&[ebml_uint(0xE7, 0), ebml_elem(ID_BLOCKGROUP, &group)]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &[]), &[cluster], &[]);
        let (_ctx, packets) = demux_all(&file);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].duration, 123);
        let sd = &packets[0].side_data;
        assert_eq!(sd.len(), 1);
        assert_eq!(sd[0].0, AV_PKT_DATA_SKIP_SAMPLES);
        assert_eq!(sd[0].1.len(), 10);
        // -63 ns at 8 kHz rescales to 0 samples (av_rescale_q rounds).
        assert_eq!(&sd[0].1[0..4], &[0, 0, 0, 0]);

        // Positive discard padding: 5 ms at 48 kHz -> 240 samples in the
        // second u32 (skip_samples = 0, discard_padding = 240).
        let dp = ebml_elem(ID_DISCARD_PADDING, &[0x00, 0x4C, 0x4B, 0x40]);
        let group = cat(&[ebml_elem(ID_BLOCK, &[0x81, 0, 0, 0, 1, 2, 3]), dp]);
        let cluster = cat(&[ebml_uint(0xE7, 0), ebml_elem(ID_BLOCKGROUP, &group)]);
        let file = build_mkv(
            &audio_track_rate(1, "A_PCM/INT/LIT", 48000.0, &[]),
            &[cluster],
            &[],
        );
        let (_ctx, packets) = demux_all(&file);
        let dp = u32::from_le_bytes(packets[0].side_data[0].1[4..8].try_into().unwrap());
        assert_eq!(dp, 240);
    }

    #[test]
    fn header_stripping_prepends_codec_private() {
        // ContentEncodingScope = 1 (block data), algorithm = 3 (header
        // stripping), settings = the stripped prefix.
        let compression = cat(&[
            ebml_uint(0x4254, 3),
            ebml_elem(0x4255, b"PRE"),
        ]);
        let enc = cat(&[
            ebml_uint(0x5032, 1),
            ebml_elem(0x5034, &compression),
        ]);
        let encodings = ebml_elem(0x6D80, &ebml_elem(0x6240, &enc));
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"FIX")]);
        let file = build_mkv(
            &audio_track(1, "A_PCM/INT/LIT", &encodings),
            &[cluster],
            &[],
        );
        let (_ctx, packets) = demux_all(&file);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), b"PREFIX");
    }

    #[test]
    fn zlib_compressed_blocks_are_inflated() {
        let compressed = crate::inflate::deflate_zlib_stored(b"hello zlib");
        let compression = ebml_uint(0x4254, 0); // ZLIB (default)
        let enc = cat(&[
            ebml_uint(0x5032, 1),
            ebml_elem(0x5034, &compression),
        ]);
        let encodings = ebml_elem(0x6D80, &ebml_elem(0x6240, &enc));
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, &compressed)]);
        let file = build_mkv(
            &audio_track(1, "A_PCM/INT/LIT", &encodings),
            &[cluster],
            &[],
        );
        let (_ctx, packets) = demux_all(&file);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), b"hello zlib");
    }

    #[test]
    fn cues_seek_to_cluster_and_skip_until_keyframe() {
        let c0 = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"a")]);
        let c1 = cat(&[ebml_uint(0xE7, 100), simple_block(1, 0, 0x80, b"b")]);
        let c2 = cat(&[ebml_uint(0xE7, 200), simple_block(1, 0, 0x80, b"c")]);
        let file = build_mkv(
            &audio_track(1, "A_PCM/INT/LIT", &[]),
            &[c0, c1, c2],
            &[(0, 1, 0), (100, 1, 1), (200, 1, 2)],
        );
        let mut demux = MatroskaDemuxer::new();
        let mut ctx = AVFormatContext::new("synthetic.mkv");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.cues.len(), 3);
        // Seek to 150 ms in AV_TIME_BASE units: picks the 100 ms cue.
        demux.read_seek(&mut ctx, &mut io, 150_000, false).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), b"b");
    }

    #[test]
    fn track_dispositions_from_flags() {
        let extra = cat(&[
            ebml_uint(0x88, 0), // FlagDefault
            ebml_uint(0x55AA, 1), // FlagForced
            ebml_uint(0x55AF, 1), // FlagCommentary
            ebml_uint(0x55AB, 1), // FlagHearingImpaired
            ebml_uint(0x55AC, 1), // FlagVisualImpaired
            ebml_uint(0x55AE, 1), // FlagOriginal
        ]);
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"x")]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &extra), &[cluster], &[]);
        let (ctx, _packets) = demux_all(&file);
        let d = ctx.streams[0].disposition;
        use rustmpeg_format_core::context::disposition;
        assert_eq!(d & disposition::DEFAULT, 0);
        assert_eq!(d & disposition::FORCED, disposition::FORCED);
        assert_eq!(d & disposition::COMMENT, disposition::COMMENT);
        assert_eq!(d & disposition::HEARING_IMPAIRED, disposition::HEARING_IMPAIRED);
        assert_eq!(d & disposition::VISUAL_IMPAIRED, disposition::VISUAL_IMPAIRED);
        assert_eq!(d & disposition::ORIGINAL, disposition::ORIGINAL);
        // Second TrackFlagOriginal overwrites the first: 0 -> DUB.
        let extra = cat(&[ebml_uint(0x55AE, 1), ebml_uint(0x55AE, 0)]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &extra), &[], &[]);
        let (ctx, _packets) = demux_all(&file);
        assert_eq!(ctx.streams[0].disposition & disposition::DUB, disposition::DUB);
        assert_eq!(ctx.streams[0].disposition & disposition::ORIGINAL, 0);
    }

    #[test]
    fn display_dimensions_become_sample_aspect_ratio() {
        let video = cat(&[
            ebml_uint(0xB0, 64),
            ebml_uint(0xBA, 48),
            ebml_uint(0x54B0, 128),
            ebml_uint(0x54BA, 48),
        ]);
        let track = cat(&[
            ebml_uint(0xD7, 1),
            ebml_uint(0x83, 1),
            ebml_elem(0x86, b"V_UNCOMPRESSED"),
            ebml_elem(0xE0, &video),
        ]);
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"x")]);
        let file = build_mkv(&track, &[cluster], &[]);
        let (ctx, _packets) = demux_all(&file);
        // display 128x48 over 64x48 -> SAR 2:1.
        assert_eq!(ctx.streams[0].sample_aspect_ratio, AVRational::new(2, 1));
    }

    #[test]
    fn seek_skips_packets_before_the_cue() {
        let c0 = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"k0")]);
        // Cluster 1 starts at 100: a block at 50 (before the cue), a
        // non-key block at 100 and a key block at 150.
        let c1 = cat(&[
            ebml_uint(0xE7, 100),
            simple_block(1, -50, 0x00, b"old"),
            simple_block(1, 0, 0x00, b"n100"),
            simple_block(1, 50, 0x80, b"k150"),
        ]);
        let file = build_mkv(
            &audio_track(1, "A_PCM/INT/LIT", &[]),
            &[c0, c1],
            &[(0, 1, 0), (100, 1, 1)],
        );
        let mut demux = MatroskaDemuxer::new();
        let mut ctx = AVFormatContext::new("synthetic.mkv");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        demux.read_seek(&mut ctx, &mut io, 120_000, false).unwrap();
        // 50 < skip_to_timecode 100: dropped. The non-key 100 is kept (the
        // keyframe flag only clears on the next key frame), then 150.
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.data(), b"n100");
        assert_eq!(p2.data(), b"k150");
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

        // No cue at or before the target: upstream falls back to generic
        // seeking, reported as -1.
        let mut demux = MatroskaDemuxer::new();
        let mut ctx = AVFormatContext::new("synthetic.mkv");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.read_seek(&mut ctx, &mut io, -1_000_000, false), Err(-1));
    }

    #[test]
    fn block_additional_becomes_side_data() {
        let more = cat(&[
            ebml_uint(0xEE, 1), // BlockAddID
            ebml_elem(0xA5, b"meta"), // BlockAdditional
        ]);
        let additions = ebml_elem(0x75A1, &ebml_elem(0xA6, &more));
        let group = cat(&[
            ebml_elem(ID_BLOCK, &[0x81, 0, 0, 0, 1, 2]),
            additions,
        ]);
        let cluster = cat(&[ebml_uint(0xE7, 0), ebml_elem(ID_BLOCKGROUP, &group)]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &[]), &[cluster], &[]);
        let (_ctx, packets) = demux_all(&file);
        assert_eq!(packets.len(), 1);
        let (kind, data) = &packets[0].side_data[0];
        assert_eq!(*kind, AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL);
        // 8-byte big-endian BlockAddID followed by the payload.
        assert_eq!(data, &[0, 0, 0, 0, 0, 0, 0, 1, b'm', b'e', b't', b'a']);
    }

    #[test]
    fn webvtt_block_splits_id_settings_text() {
        let body = b"cue1\r\nline:0\r\nHello\r\n\r\n";
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x00, body)]);
        let file = build_mkv(
            &subtitle_track(1, "D_WEBVTT/SUBTITLES"),
            &[cluster],
            &[],
        );
        let (ctx, packets) = demux_all(&file);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_WEBVTT);
        assert_eq!(packets.len(), 1);
        let pkt = &packets[0];
        assert_eq!(pkt.data(), b"Hello");
        assert_eq!(pkt.pts, 0);
        let id = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_WEBVTT_IDENTIFIER)
            .unwrap();
        assert_eq!(id.1, b"cue1");
        let settings = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_WEBVTT_SETTINGS)
            .unwrap();
        assert_eq!(settings.1, b"line:0");
    }

    #[test]
    fn track_timestamp_scale_scales_time_and_timebase() {
        let extra = ebml_float(0x23314F, 2.0);
        let cluster = cat(&[ebml_uint(0xE7, 100), simple_block(1, 0, 0x80, b"x")]);
        let file = build_mkv(&audio_track(1, "A_PCM/INT/LIT", &extra), &[cluster], &[]);
        let (ctx, packets) = demux_all(&file);
        // time_scale 2: st tb = av_reduce(2_000_000, 1e9) = 1/500.
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 500));
        // cluster 100 in track tb = 100 / 2 = 50.
        assert_eq!(packets[0].pts, 50);
    }

    fn video_track(number: u64, codec: &str, extra: &[u8]) -> Vec<u8> {
        let video = cat(&[ebml_uint(0xB0, 64), ebml_uint(0xBA, 48)]);
        cat(&[
            ebml_uint(0xD7, number),
            ebml_uint(0x73C5, number),
            ebml_uint(0x83, 1),
            ebml_elem(0x86, codec.as_bytes()),
            ebml_elem(0xE0, &video),
            extra.to_vec(),
        ])
    }

    fn vfw_private(size_field: u32, bits: u16, tag: &[u8; 4], trailing: &[u8]) -> Vec<u8> {
        let mut p = vec![0u8; 40];
        p[0..4].copy_from_slice(&size_field.to_le_bytes());
        p[14..16].copy_from_slice(&bits.to_le_bytes());
        p[16..20].copy_from_slice(tag);
        p.extend_from_slice(trailing);
        p
    }

    #[test]
    fn vfw_codec_private_strips_padding_and_falls_back_to_movvideo_tags() {
        // BITMAPINFOHEADER + 1 byte of real extradata + 1 padding byte:
        // biSize = 41 (odd), codec_priv.size = 42 -> the padding is stripped,
        // extradata is the single 0xAA byte. 'raw ' is only in
        // ff_codec_movvideo_tags (RAWVIDEO), not in ff_codec_bmp_tags.
        let priv_data = vfw_private(41, 24, b"raw ", &[0xAA, 0x00]);
        let extra = ebml_elem(0x63A2, &priv_data);
        let cluster = cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"frame")]);
        let file = build_mkv(&video_track(1, "V_MS/VFW/FOURCC", &extra), &[cluster], &[]);
        let (ctx, packets) = demux_all(&file);
        let v = &ctx.streams[0];
        assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        assert_eq!(v.codecpar.codec_tag, u32::from_le_bytes(*b"raw "));
        assert_eq!(v.codecpar.bits_per_coded_sample, 24);
        assert_eq!(v.codecpar.extradata, vec![0xAA]);
        // The 42-byte element was truncated to the real 41 bytes.
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), b"frame");
        assert_eq!(packets[0].pts, AV_NOPTS_VALUE);
        assert_eq!(packets[0].dts, 0);

        // Verify the track itself went through ms_compat and had its
        // CodecPrivate truncated.
        let mut demux = MatroskaDemuxer::new();
        let mut ctx = AVFormatContext::new("synthetic.mkv");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert!(demux.tracks[0].ms_compat);
        assert_eq!(demux.tracks[0].codec_priv.len(), 41);
    }

    #[test]
    fn vfw_codec_private_uses_bmp_tags() {
        // MSVC is in ff_codec_bmp_tags -> MSVIDEO1.
        let priv_data = vfw_private(40, 16, b"MSVC", &[]);
        let extra = ebml_elem(0x63A2, &priv_data);
        let file = build_mkv(
            &video_track(1, "V_MS/VFW/FOURCC", &extra),
            &[cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"x")])],
            &[],
        );
        let (ctx, packets) = demux_all(&file);
        let v = &ctx.streams[0];
        assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_MSVIDEO1);
        assert_eq!(v.codecpar.codec_tag, u32::from_le_bytes(*b"MSVC"));
        assert_eq!(v.codecpar.bits_per_coded_sample, 16);
        assert!(v.codecpar.extradata.is_empty());
        assert_eq!(packets.len(), 1);
    }

    #[test]
    fn acm_codec_private_parses_waveformatex() {
        // WAVEFORMATEXTENSIBLE (tag 0xFFFE, cbSize 22): 2 channels, 48000 Hz,
        // 16 bits, block align 4, mask FL|FR, PCM subformat GUID.
        let mut priv_data = Vec::new();
        priv_data.extend_from_slice(&0xFFFEu16.to_le_bytes());
        priv_data.extend_from_slice(&2u16.to_le_bytes());
        priv_data.extend_from_slice(&48000u32.to_le_bytes());
        priv_data.extend_from_slice(&192_000u32.to_le_bytes());
        priv_data.extend_from_slice(&4u16.to_le_bytes());
        priv_data.extend_from_slice(&16u16.to_le_bytes());
        priv_data.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        priv_data.extend_from_slice(&16u16.to_le_bytes()); // valid bits
        priv_data.extend_from_slice(&3u32.to_le_bytes()); // channel mask
        priv_data.extend_from_slice(&1u32.to_le_bytes()); // subformat tag
        priv_data.extend_from_slice(&[
            0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
        ]);
        let extra = ebml_elem(0x63A2, &priv_data);
        let file = build_mkv(
            &audio_track(1, "A_MS/ACM", &extra),
            &[cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"x")])],
            &[],
        );
        let (ctx, _packets) = demux_all(&file);
        let a = &ctx.streams[0];
        assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(a.codecpar.codec_tag, 1);
        // Matroska's Audio/SamplingFrequency (8000 in audio_track) wins over
        // WAVEFORMATEX, matching mka_parse_audio().
        assert_eq!(a.codecpar.sample_rate, 8000);
        // WAVEFORMATEXTENSIBLE's native layout survives (2 channels).
        assert_eq!(a.codecpar.ch_layout.mask, 3);
        assert_eq!(a.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(a.codecpar.bits_per_coded_sample, 16);
        assert_eq!(a.codecpar.block_align, 4);
        // Computed inside ff_get_wav_header at the WAVEFORMATEX rate.
        assert_eq!(a.codecpar.bit_rate, 1_536_000);
        // No extradata was allocated by ff_get_wav_header (cbSize was consumed
        // by the WAVEFORMATEXTENSIBLE fields), so matroska_parse_tracks()'s
        // `!par->extradata && codec_priv.size > extradata_offset` fallback
        // copies CodecPrivate[18..] (the 22-byte extension) verbatim.
        assert_eq!(a.codecpar.extradata.len(), 22);
        assert_eq!(a.codecpar.extradata, priv_data[18..]);
    }

    #[test]
    fn acm_codec_private_uses_wav_tags() {
        // Plain 14-byte WAVEFORMAT: tag 1, 1 channel, 8000 Hz, 8 bit.
        let mut priv_data = Vec::new();
        priv_data.extend_from_slice(&1u16.to_le_bytes());
        priv_data.extend_from_slice(&1u16.to_le_bytes());
        priv_data.extend_from_slice(&8000u32.to_le_bytes());
        priv_data.extend_from_slice(&8000u32.to_le_bytes());
        priv_data.extend_from_slice(&1u16.to_le_bytes());
        let extra = ebml_elem(0x63A2, &priv_data);
        let file = build_mkv(
            &audio_track(1, "A_MS/ACM", &extra),
            &[cat(&[ebml_uint(0xE7, 0), simple_block(1, 0, 0x80, b"x")])],
            &[],
        );
        let (ctx, _packets) = demux_all(&file);
        let a = &ctx.streams[0];
        assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(a.codecpar.codec_tag, 1);
        assert_eq!(a.codecpar.sample_rate, 8000);
        assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(a.codecpar.bits_per_coded_sample, 8);
        assert_eq!(a.codecpar.block_align, 1);
        assert_eq!(a.codecpar.bit_rate, 64_000);
    }
}
