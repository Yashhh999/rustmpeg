//! MPEG-DASH ISO BMFF segmenter - literal port of `libavformat/dashenc.c`
//! (`ff_dash_muxer`), FFmpeg release/9.1.
//!
//! The muxer is `AVFMT_NOFILE`: it never writes to the output `AVIOContext`
//! handed to [`OutputFormat`]. Instead it opens its own files through a
//! [`DashIo`] backend (the C `s->io_open` / `ff_format_io_close` /
//! `ff_rename` / `ffurl_delete` surface): the MPD manifest, one init segment
//! plus one media segment file per stream (or a single shared file in
//! `single_file` mode), and optional HLS playlists (`master.m3u8`,
//! `media_<id>.m3u8`).
//!
//! # Rust model
//!
//! * `DASHContext` is [`DashMuxer::c`]; the C `s->priv_data` is a Rust field
//!   because the local [`AVFormatContext`] carries an opaque `priv_data`.
//! * `OutputStream.ctx` (the private per-stream `AVFormatContext *ctx` that
//!   chains packets into the mp4/webm segment muxer) is a [`DashInnerCtx`].
//!   The real mp4/webm muxers live in other crates; the segment-muxer vtable
//!   (`avformat_init_output` / `avformat_write_header` / `av_write_frame` /
//!   `av_write_trailer` / the `avio_*` dyn-buffer calls) is abstracted by the
//!   [`DashSegmentMuxer`] trait and created by [`DashSegmentMuxerFactory`].
//!   [`NullSegmentMuxer`] is the default: it concatenates packet payloads so
//!   the whole dashenc state machine runs, but the segment bytes are **not**
//!   real mp4/webm (documented limit, see below).
//! * `Segment **segments` is `Vec<Segment>`; the C pointer-array realloc /
//!   `memmove` become `Vec` push / `drain`.
//! * `AVDictionary *` is [`AVDictionary`]; stream metadata (a
//!   `Vec<(String, String)>` on [`AVStream`]) is looked up with the same
//!   case-insensitive first-match rule as `av_dict_get`.
//! * `char file[1024]` / `char codec_str[100]` are `String`; the C fixed-size
//!   truncation is reproduced where it is observable (`codec_str` through
//!   `AVBPrint`'s 100-byte cap, segment names through the 1024-byte
//!   `ff_dash_fill_tmpl_params` buffer).
//! * `avio_printf` is a local formatter; C `%d`/`%s`/`PRId64` map to Rust
//!   `{}`, `%.3f`/`%.2f` to `{:.3}`/`{:.2}` (both round-half-to-even like
//!   C's default FP rounding).
//! * `AVPacket *pkt` in `dash_write_packet` is mutated in C (duration guess,
//!   MAKE_ZERO pts/dts shift, PRFT side data). The [`OutputFormat`] trait
//!   hands `&AVPacket`, so the packet is cloned and the mutations apply to the
//!   clone that is chained into the inner muxer (the C caller unrefs its copy
//!   right after, so this is not observable).
//!
//! # Documented limits
//!
//! * The inner segment muxer is pluggable. The shipped [`NullSegmentMuxer`]
//!   produces no real mp4/webm atoms, so segment *bytes* differ from upstream
//!   and every manifest field that depends on segment sizes differs too:
//!   `single_file` byte ranges, `master.m3u8` BANDWIDTH (muxer overhead) and
//!   the average-bitrate fallback. The default `use_template`+`use_timeline`
//!   MPD only depends on timestamps/options and is byte-identical (oracle
//!   tested). The oracle test sets the outer stream `time_base` to the value
//!   the real inner muxer installs during `avformat_init_output` (matroska:
//!   1/1000 video, 1/sample_rate audio; mp4: 1/12800 video) so the manifest
//!   `timescale` matches.
//! * Network protocols (http/https/ftp) are not modelled: [`DashIo`] only
//!   provides local file / in-memory backends. The `http_persistent`
//!   connection-reuse branch of `dashenc_io_open`/`dashenc_io_close` and the
//!   HTTP DELETE path of `dashenc_delete_file` are therefore unreachable.
//! * `av_parser` needs a [`ParserRegistry`]; the default is empty, so
//!   `frag_type=pframes` / trick-mode fall back exactly like upstream when no
//!   parser is found (`FRAG_TYPE_PFRAMES` -> none/every_frame). Callers that
//!   need pframes register the codec parsers first.
//! * `AVFormatContext` has no `avoid_negative_ts` / `strict_std_compliance` /
//!   `io_open` fields; they are carried on [`DashMuxer`] (`avoid_negative_ts`,
//!   `strict_std_compliance`, `io`) and default to `AVFMT_AVOID_NEG_TS_AUTO`,
//!   `FF_COMPLIANCE_NORMAL` and [`StdDashIo`].
//! * `av_log` calls are omitted (no log context; they have no observable
//!   effect on state or output).
//! * `format_date` uses the UTC civil-calendar conversion (like
//!   `hlsplaylist.rs`); `gmtime_r` returning NULL (out-of-range `time_t`)
//!   yields an empty string. The C caller leaves the buffer untouched in that
//!   case (an uninitialized read in `write_manifest`); the port models the
//!   initialized-empty behaviour.
//! * `ff_rename` / `ffurl_delete` are implemented with `std::fs` (the local
//!   `os_support`/`url` ports do not carry them).
//! * The C `strrchr(dirname, '/')` split is reproduced verbatim: only forward
//!   slashes separate the directory, so a Windows backslash path yields an
//!   empty dirname (all files land in the cwd) exactly like upstream.
//! * `strtol` is modelled as a saturating i64 parse truncated to i32; the C
//!   `long` is 64-bit on the oracle (LP64). Ordinary adaptation-set ids are
//!   identical.
//! * `dash_write_packet`'s `os`/`as` borrows are scoped into blocks because
//!   the C code holds `OutputStream *` / `AdaptationSet *` pointers across
//!   calls that in Rust would alias `&mut DASHContext`; the state machine is
//!   otherwise line-for-line.
//! * `dash_check_bitstream` (the `.check_bitstream` callback) is not modelled:
//!   the local `OutputFormat` trait has no `check_bitstream` and the
//!   inner-muxer abstraction carries no bitstream filter. It only forwards to
//!   the inner mp4/webm muxer's `check_bitstream` and moves the BSF, which is
//!   meaningless without the real inner muxer.
//! * The `AVOption options[]` table and the `ff_dash_muxer` registration are
//!   not ported: the local model has no AVOption/AVClass machinery, so the
//!   options are plain `pub` fields on [`DashMuxer`] / [`DASHContext`] with
//!   the upstream defaults (e.g. `seg_duration = 5000000`, `use_template =
//!   use_timeline = 1`, `extra_window_size = 5`, `write_prft = -1`,
//!   `profile = MPD_PROFILE_DASH`, `min/max_playback_rate = 1/1`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::wildcard_imports
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::rc::Rc;

use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, avcodec_free_context, avcodec_parameters_to_context,
    FF_COMPLIANCE_EXPERIMENTAL, FF_COMPLIANCE_NORMAL, FF_COMPLIANCE_STRICT, AV_PKT_DATA_NEW_EXTRADATA,
    AV_PKT_DATA_PRFT,
};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_OPUS,
    AV_CODEC_ID_VORBIS, AV_CODEC_ID_VP8, AV_CODEC_ID_VP9,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::{
    av_packet_get_side_data, av_packet_new_side_data, AV_PRODUCER_REFERENCE_TIME_SIZE,
};
use rustmpeg_codec_core::parser::{
    av_parser_close, av_parser_init, av_parser_parse2, ParserRegistry, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{
    AVFormatContext, AVStream, AV_TIME_BASE, AV_TIME_BASE_Q, OutputFormat,
};
use rustmpeg_format_core::hlsplaylist::{
    ff_hls_write_audio_rendition, ff_hls_write_end_list, ff_hls_write_file_entry,
    ff_hls_write_init_file, ff_hls_write_playlist_header, ff_hls_write_playlist_version,
    ff_hls_write_stream_info, PLAYLIST_TYPE_NONE,
};
use rustmpeg_format_core::mux::{AVFMT_AVOID_NEG_TS_AUTO, AVFMT_AVOID_NEG_TS_MAKE_ZERO};
use rustmpeg_util::avstring::{
    av_escape, av_strnstr, av_strireplace, av_strstart, AVEscapeMode,
    AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES, AV_ESCAPE_FLAG_XML_SINGLE_QUOTES,
};
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::error::{
    AVERROR_EXPERIMENTAL, AVERROR_MUXER_NOT_FOUND, AV_NOPTS_VALUE,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::intreadwrite::{av_rb32, av_rl32};
use rustmpeg_util::mathematics::{av_compare_ts, av_rescale_q};
use rustmpeg_util::opt::{
    av_dict_copy, av_dict_get, av_dict_set, av_dict_set_int, AVDictionary, AV_DICT_APPEND,
    AV_DICT_DONT_OVERWRITE,
};
use rustmpeg_util::parseutils::av_parse_time;
use rustmpeg_util::rational::{av_cmp_q, av_div_q, av_reduce, AVRational};
use rustmpeg_util::time::av_gettime;
use rustmpeg_util::{AVPacket, pkt_flag};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(ENOENT)`.
const AVERROR_ENOENT: i32 = -2;
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = -5;

/// `SEGMENT_TYPE_AUTO`.
pub const SEGMENT_TYPE_AUTO: i32 = 0;
/// `SEGMENT_TYPE_MP4`.
pub const SEGMENT_TYPE_MP4: i32 = 1;
/// `SEGMENT_TYPE_WEBM`.
pub const SEGMENT_TYPE_WEBM: i32 = 2;
/// `SEGMENT_TYPE_NB`.
pub const SEGMENT_TYPE_NB: i32 = 3;

/// `FRAG_TYPE_NONE`.
pub const FRAG_TYPE_NONE: i32 = 0;
/// `FRAG_TYPE_EVERY_FRAME`.
pub const FRAG_TYPE_EVERY_FRAME: i32 = 1;
/// `FRAG_TYPE_DURATION`.
pub const FRAG_TYPE_DURATION: i32 = 2;
/// `FRAG_TYPE_PFRAMES`.
pub const FRAG_TYPE_PFRAMES: i32 = 3;
/// `FRAG_TYPE_NB`.
pub const FRAG_TYPE_NB: i32 = 4;

/// `MPD_PROFILE_DASH`.
pub const MPD_PROFILE_DASH: i32 = 1;
/// `MPD_PROFILE_DVB`.
pub const MPD_PROFILE_DVB: i32 = 2;

/// `DASH_MAX_AVAILABILITY_START_TIME_MS` (`INT64_MAX / 1000`).
pub const DASH_MAX_AVAILABILITY_START_TIME_MS: i64 = i64::MAX / 1000;
/// `DASH_MAX_SUGGESTED_PRESENTATION_DELAY` (`INT_MAX * AV_TIME_BASE + AV_TIME_BASE - 1`).
pub const DASH_MAX_SUGGESTED_PRESENTATION_DELAY: i64 =
    i32::MAX as i64 * AV_TIME_BASE + AV_TIME_BASE - 1;

/// `AVProducerReferenceTime` (libavcodec/packet.h): `int64_t wallclock; int flags;`
/// (16 bytes with padding, the on-wire side-data size).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVProducerReferenceTime {
    /// `wallclock` (microseconds since the epoch).
    pub wallclock: i64,
    /// `flags` (0 = encoder, 24 = captured).
    pub flags: i32,
}

/// Deserialize a 16-byte PRFT side-data payload (little endian, per the C
/// struct layout on the oracle platform).
#[must_use]
pub fn prft_from_bytes(b: &[u8]) -> AVProducerReferenceTime {
    let wallclock = i64::from_le_bytes(b[0..8].try_into().unwrap_or([0; 8]));
    let flags = i32::from_le_bytes(b[8..12].try_into().unwrap_or([0; 4]));
    AVProducerReferenceTime { wallclock, flags }
}

/// Serialize a PRFT into the 16-byte side-data layout.
#[must_use]
pub fn prft_to_bytes(p: &AVProducerReferenceTime) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&p.wallclock.to_le_bytes());
    b[8..12].copy_from_slice(&p.flags.to_le_bytes());
    b
}

/// `Segment` (dashenc.c).
#[derive(Debug, Clone, Default)]
pub struct Segment {
    /// `char file[1024]`.
    pub file: String,
    /// `start_pos`.
    pub start_pos: i64,
    /// `range_length`.
    pub range_length: i32,
    /// `index_length`.
    pub index_length: i32,
    /// `time`.
    pub time: i64,
    /// `prog_date_time`.
    pub prog_date_time: f64,
    /// `duration`.
    pub duration: i64,
    /// `n` (zero-initialized upstream, unused).
    pub n: i32,
}

/// `AdaptationSet` (dashenc.c).
#[derive(Debug, Clone, Default)]
pub struct AdaptationSet {
    /// `id`.
    pub id: i32,
    /// `descriptor` (`char *`, NULL when unset).
    pub descriptor: Option<String>,
    /// `seg_duration`.
    pub seg_duration: i64,
    /// `frag_duration`.
    pub frag_duration: i64,
    /// `frag_type`.
    pub frag_type: i32,
    /// `media_type` (`AVMediaType`).
    pub media_type: i32,
    /// `metadata`.
    pub metadata: Option<AVDictionary>,
    /// `min_frame_rate`.
    pub min_frame_rate: AVRational,
    /// `max_frame_rate`.
    pub max_frame_rate: AVRational,
    /// `ambiguous_frame_rate`.
    pub ambiguous_frame_rate: i32,
    /// `max_frag_duration`.
    pub max_frag_duration: i64,
    /// `max_width`.
    pub max_width: i32,
    /// `max_height`.
    pub max_height: i32,
    /// `nb_streams`.
    pub nb_streams: i32,
    /// `par`.
    pub par: AVRational,
    /// `trick_idx`.
    pub trick_idx: i32,
}

/// The private per-stream inner `AVFormatContext *ctx` (the mp4/webm segment
/// muxer). Only the fields dashenc touches are modelled; the muxer vtable is
/// [`DashSegmentMuxer`].
#[derive(Debug)]
pub struct DashInnerCtx {
    /// `ctx->oformat->name` ("mp4" / "webm").
    pub oformat_name: &'static str,
    /// `ctx->streams` (exactly one stream, index 0).
    pub streams: Vec<AVStream>,
    /// `ctx->avoid_negative_ts`.
    pub avoid_negative_ts: i32,
    /// `ctx->flags`.
    pub flags: i32,
    /// `ctx->url` (single_file mode).
    pub url: String,
    /// `ctx->strict_std_compliance`.
    pub strict_std_compliance: i32,
    /// The segment muxer vtable.
    pub muxer: Box<dyn DashSegmentMuxer>,
}

impl DashInnerCtx {
    /// `avformat_alloc_context` + `avformat_new_stream` +
    /// `avcodec_parameters_copy` + the stream field copies of `dash_init`.
    #[must_use]
    pub fn new(
        oformat_name: &'static str,
        par: &AVCodecParameters,
        time_base: AVRational,
        avg_frame_rate: AVRational,
        sar: AVRational,
        muxer: Box<dyn DashSegmentMuxer>,
    ) -> Self {
        let mut st = AVStream::new(0);
        st.codecpar = par.clone_params();
        st.time_base = time_base;
        st.avg_frame_rate = avg_frame_rate;
        st.sample_aspect_ratio = sar;
        Self {
            oformat_name,
            streams: vec![st],
            avoid_negative_ts: AVFMT_AVOID_NEG_TS_AUTO,
            flags: 0,
            url: String::new(),
            strict_std_compliance: 0,
            muxer,
        }
    }
}

/// The inner segment-muxer vtable: the `avformat_*` / `avio_*` calls dashenc
/// makes on its private `AVFormatContext *ctx` / `ctx->pb`.
pub trait DashSegmentMuxer: fmt::Debug {
    /// `avformat_init_output(ctx, &opts)`.
    fn init_output(&mut self, opts: &AVDictionary) -> Result<(), i32>;
    /// `avformat_write_header(ctx, NULL)`.
    fn write_header(&mut self) -> Result<(), i32>;
    /// `av_write_frame(ctx, pkt)`; `None` models the `av_write_frame(ctx, NULL)`
    /// flush call (also `ff_write_chained` passes the packet through here).
    fn write_frame(&mut self, pkt: Option<&AVPacket>) -> Result<(), i32>;
    /// `av_write_trailer(ctx)`.
    fn write_trailer(&mut self) -> Result<(), i32>;
    /// `avio_tell(ctx->pb)`.
    fn tell(&self) -> i64;
    /// `avio_flush(ctx->pb)`.
    fn flush(&mut self);
    /// `avio_get_dyn_buf(ctx->pb, &buf)` (non-single-file streaming).
    fn dyn_buf(&self) -> &[u8];
    /// `avio_close_dyn_buf(ctx->pb, &buffer)` (non-single-file).
    fn close_dyn_buf(&mut self) -> Vec<u8>;
    /// `avio_open_dyn_buf(&ctx->pb)` (non-single-file re-open).
    fn open_dyn_buf(&mut self) -> Result<(), i32>;
    /// Raw write to `ctx->pb` (`write_styp` on the dyn buffer).
    fn write_raw(&mut self, data: &[u8]) -> Result<(), i32>;
    /// `s->io_open(s, &ctx->pb, filename, ...)` in single_file mode.
    fn attach_pb(&mut self, pb: Box<dyn AvioWrite>) -> Result<(), i32>;
    /// `ff_format_io_close(s, &ctx->pb)` in single_file mode.
    fn close_pb(&mut self) -> Result<(), i32>;
}

/// Creates the private inner segment muxer for one stream
/// (`avformat_alloc_context` + `av_guess_format` + `avformat_init_output`).
pub trait DashSegmentMuxerFactory {
    /// `av_guess_format(format_name, NULL, NULL)` + context allocation.
    /// Returns `AVERROR_MUXER_NOT_FOUND` when the format is unavailable.
    fn create(&mut self, format_name: &'static str) -> Result<Box<dyn DashSegmentMuxer>, i32>;
}

/// `OutputStream` (dashenc.c).
pub struct OutputStream {
    /// `ctx` (NULL before `dash_init` allocates it).
    pub ctx: Option<DashInnerCtx>,
    /// `ctx_inited`.
    pub ctx_inited: bool,
    /// `as_idx`.
    pub as_idx: i32,
    /// `out` (the segment / init file `AVIOContext *`).
    pub out: Option<Box<dyn AvioWrite>>,
    /// `parser`.
    pub parser: Option<rustmpeg_codec_core::parser::AVCodecParserContext>,
    /// `parser_avctx`.
    pub parser_avctx: Option<rustmpeg_codec_core::avcodec::AVCodecContext>,
    /// `packets_written`.
    pub packets_written: i32,
    /// `initfile`.
    pub initfile: String,
    /// `init_start_pos`.
    pub init_start_pos: i64,
    /// `pos`.
    pub pos: i64,
    /// `init_range_length`.
    pub init_range_length: i32,
    /// `nb_segments`.
    pub nb_segments: i32,
    /// `segments_size`.
    pub segments_size: i32,
    /// `segment_index`.
    pub segment_index: i32,
    /// `seg_duration`.
    pub seg_duration: i64,
    /// `frag_duration`.
    pub frag_duration: i64,
    /// `last_duration`.
    pub last_duration: i64,
    /// `segments` (`Segment **`).
    pub segments: Vec<Segment>,
    /// `first_pts`.
    pub first_pts: i64,
    /// `start_pts`.
    pub start_pts: i64,
    /// `max_pts`.
    pub max_pts: i64,
    /// `last_dts`.
    pub last_dts: i64,
    /// `last_pts`.
    pub last_pts: i64,
    /// `last_flags`.
    pub last_flags: i32,
    /// `bit_rate`.
    pub bit_rate: i32,
    /// `first_segment_bit_rate`.
    pub first_segment_bit_rate: i32,
    /// `segment_type`.
    pub segment_type: i32,
    /// `format_name`.
    pub format_name: Option<&'static str>,
    /// `extension_name`.
    pub extension_name: Option<&'static str>,
    /// `single_file_name`.
    pub single_file_name: Option<String>,
    /// `init_seg_name`.
    pub init_seg_name: Option<String>,
    /// `media_seg_name`.
    pub media_seg_name: Option<String>,
    /// `codec_str` (`char[100]`).
    pub codec_str: String,
    /// `written_len`.
    pub written_len: i32,
    /// `filename`.
    pub filename: String,
    /// `full_path`.
    pub full_path: String,
    /// `temp_path`.
    pub temp_path: String,
    /// `availability_time_offset`.
    pub availability_time_offset: f64,
    /// `producer_reference_time`.
    pub producer_reference_time: AVProducerReferenceTime,
    /// `producer_reference_time_str` (`char[100]`).
    pub producer_reference_time_str: String,
    /// `total_pkt_size`.
    pub total_pkt_size: i32,
    /// `total_pkt_duration`.
    pub total_pkt_duration: i64,
    /// `muxer_overhead`.
    pub muxer_overhead: i32,
    /// `frag_type`.
    pub frag_type: i32,
    /// `gop_size`.
    pub gop_size: i64,
    /// `sar`.
    pub sar: AVRational,
    /// `coding_dependency`.
    pub coding_dependency: i32,
}

impl Default for OutputStream {
    fn default() -> Self {
        Self {
            ctx: None,
            ctx_inited: false,
            as_idx: 0,
            out: None,
            parser: None,
            parser_avctx: None,
            packets_written: 0,
            initfile: String::new(),
            init_start_pos: 0,
            pos: 0,
            init_range_length: 0,
            nb_segments: 0,
            segments_size: 0,
            segment_index: 0,
            seg_duration: 0,
            frag_duration: 0,
            last_duration: 0,
            segments: Vec::new(),
            first_pts: AV_NOPTS_VALUE,
            // av_mallocz zero-initializes start_pts/last_pts; dash_init only
            // overwrites first_pts/max_pts/last_dts with AV_NOPTS_VALUE.
            start_pts: 0,
            max_pts: AV_NOPTS_VALUE,
            last_dts: AV_NOPTS_VALUE,
            last_pts: 0,
            last_flags: 0,
            bit_rate: 0,
            first_segment_bit_rate: 0,
            segment_type: SEGMENT_TYPE_AUTO,
            format_name: None,
            extension_name: None,
            single_file_name: None,
            init_seg_name: None,
            media_seg_name: None,
            codec_str: String::new(),
            written_len: 0,
            filename: String::new(),
            full_path: String::new(),
            temp_path: String::new(),
            availability_time_offset: 0.0,
            producer_reference_time: AVProducerReferenceTime::default(),
            producer_reference_time_str: String::new(),
            total_pkt_size: 0,
            total_pkt_duration: 0,
            muxer_overhead: 0,
            frag_type: FRAG_TYPE_NONE,
            gop_size: 0,
            sar: AVRational::default(),
            coding_dependency: 0,
        }
    }
}

impl fmt::Debug for OutputStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutputStream")
            .field("as_idx", &self.as_idx)
            .field("segment_type", &self.segment_type)
            .field("format_name", &self.format_name)
            .field("nb_segments", &self.nb_segments)
            .field("segment_index", &self.segment_index)
            .field("seg_duration", &self.seg_duration)
            .field("frag_duration", &self.frag_duration)
            .field("frag_type", &self.frag_type)
            .field("bit_rate", &self.bit_rate)
            .field("codec_str", &self.codec_str)
            .field("packets_written", &self.packets_written)
            .finish_non_exhaustive()
    }
}

/// `DASHContext` (dashenc.c) — the muxer private state.
pub struct DASHContext {
    /// `adaptation_sets`.
    pub adaptation_sets: Option<String>,
    /// `as` / `nb_as`.
    pub as_sets: Vec<AdaptationSet>,
    /// `nb_as`.
    pub nb_as: i32,
    /// `window_size`.
    pub window_size: i32,
    /// `extra_window_size`.
    pub extra_window_size: i32,
    /// `seg_duration`.
    pub seg_duration: i64,
    /// `frag_duration`.
    pub frag_duration: i64,
    /// `remove_at_exit`.
    pub remove_at_exit: i32,
    /// `use_template`.
    pub use_template: i32,
    /// `use_timeline`.
    pub use_timeline: i32,
    /// `single_file`.
    pub single_file: i32,
    /// `streams`.
    pub streams: Vec<OutputStream>,
    /// `has_video`.
    pub has_video: i32,
    /// `last_duration`.
    pub last_duration: i64,
    /// `total_duration`.
    pub total_duration: i64,
    /// `availability_start_time` (`char[100]`).
    pub availability_start_time: String,
    /// `start_time_s` (`time_t`).
    pub start_time_s: i64,
    /// `presentation_time_offset`.
    pub presentation_time_offset: i64,
    /// `dirname` (`char[1024]`).
    pub dirname: String,
    /// `single_file_name`.
    pub single_file_name: Option<String>,
    /// `init_seg_name`.
    pub init_seg_name: Option<String>,
    /// `media_seg_name`.
    pub media_seg_name: Option<String>,
    /// `utc_timing_url`.
    pub utc_timing_url: Option<String>,
    /// `method`.
    pub method: Option<String>,
    /// `user_agent`.
    pub user_agent: Option<String>,
    /// `http_opts`.
    pub http_opts: Option<AVDictionary>,
    /// `hls_playlist`.
    pub hls_playlist: i32,
    /// `hls_master_name`.
    pub hls_master_name: Option<String>,
    /// `http_persistent`.
    pub http_persistent: i32,
    /// `master_playlist_created`.
    pub master_playlist_created: i32,
    /// `mpd_out`.
    pub mpd_out: Option<Box<dyn AvioWrite>>,
    /// `m3u8_out`.
    pub m3u8_out: Option<Box<dyn AvioWrite>>,
    /// `http_delete`.
    pub http_delete: Option<Box<dyn AvioWrite>>,
    /// `streaming`.
    pub streaming: i32,
    /// `timeout`.
    pub timeout: i64,
    /// `index_correction`.
    pub index_correction: i32,
    /// `format_options`.
    pub format_options: Option<AVDictionary>,
    /// `global_sidx`.
    pub global_sidx: i32,
    /// `segment_type_option`.
    pub segment_type_option: i32,
    /// `ignore_io_errors`.
    pub ignore_io_errors: i32,
    /// `lhls`.
    pub lhls: i32,
    /// `ldash`.
    pub ldash: i32,
    /// `master_publish_rate`.
    pub master_publish_rate: i32,
    /// `nr_of_streams_to_flush`.
    pub nr_of_streams_to_flush: i32,
    /// `nr_of_streams_flushed`.
    pub nr_of_streams_flushed: i32,
    /// `frag_type`.
    pub frag_type: i32,
    /// `write_prft`.
    pub write_prft: i32,
    /// `max_gop_size`.
    pub max_gop_size: i64,
    /// `max_segment_duration`.
    pub max_segment_duration: i64,
    /// `profile`.
    pub profile: i32,
    /// `target_latency`.
    pub target_latency: i64,
    /// `target_latency_refid`.
    pub target_latency_refid: i32,
    /// `min_playback_rate`.
    pub min_playback_rate: AVRational,
    /// `max_playback_rate`.
    pub max_playback_rate: AVRational,
    /// `update_period`.
    pub update_period: i64,
    /// `availability_start_time_ms`.
    pub availability_start_time_ms: i64,
    /// `suggested_presentation_delay`.
    pub suggested_presentation_delay: i64,
}

impl Default for DASHContext {
    fn default() -> Self {
        Self {
            adaptation_sets: None,
            as_sets: Vec::new(),
            nb_as: 0,
            window_size: 0,
            extra_window_size: 5,
            seg_duration: 5_000_000,
            frag_duration: 0,
            remove_at_exit: 0,
            use_template: 1,
            use_timeline: 1,
            single_file: 0,
            streams: Vec::new(),
            has_video: 0,
            last_duration: 0,
            total_duration: 0,
            availability_start_time: String::new(),
            start_time_s: 0,
            presentation_time_offset: 0,
            dirname: String::new(),
            single_file_name: None,
            init_seg_name: Some("init-stream$RepresentationID$.$ext$".to_string()),
            media_seg_name: Some(
                "chunk-stream$RepresentationID$-$Number%05d$.$ext$".to_string(),
            ),
            utc_timing_url: None,
            method: None,
            user_agent: None,
            http_opts: None,
            hls_playlist: 0,
            hls_master_name: Some("master.m3u8".to_string()),
            http_persistent: 0,
            master_playlist_created: 0,
            mpd_out: None,
            m3u8_out: None,
            http_delete: None,
            streaming: 0,
            timeout: -1,
            index_correction: 0,
            format_options: None,
            global_sidx: 0,
            segment_type_option: SEGMENT_TYPE_AUTO,
            ignore_io_errors: 0,
            lhls: 0,
            ldash: 0,
            master_publish_rate: 0,
            nr_of_streams_to_flush: 0,
            nr_of_streams_flushed: 0,
            frag_type: FRAG_TYPE_NONE,
            write_prft: -1,
            max_gop_size: 0,
            max_segment_duration: 0,
            profile: MPD_PROFILE_DASH,
            target_latency: 0,
            target_latency_refid: -1,
            min_playback_rate: AVRational::new(1, 1),
            max_playback_rate: AVRational::new(1, 1),
            update_period: 0,
            availability_start_time_ms: 0,
            suggested_presentation_delay: 0,
        }
    }
}

impl fmt::Debug for DASHContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DASHContext")
            .field("nb_as", &self.nb_as)
            .field("window_size", &self.window_size)
            .field("seg_duration", &self.seg_duration)
            .field("frag_duration", &self.frag_duration)
            .field("use_template", &self.use_template)
            .field("use_timeline", &self.use_timeline)
            .field("single_file", &self.single_file)
            .field("has_video", &self.has_video)
            .field("last_duration", &self.last_duration)
            .field("total_duration", &self.total_duration)
            .field("profile", &self.profile)
            .field("streaming", &self.streaming)
            .field("lhls", &self.lhls)
            .field("ldash", &self.ldash)
            .finish_non_exhaustive()
    }
}

/// Write-side file handle (`s->io_open(..., AVIO_FLAG_WRITE, ...)`).
/// `avio_close` is modelled by dropping the box (the concrete writer flushes
/// on `Drop`); `avio_flush` is still called explicitly by `dashenc_io_close`.
pub trait DashIo {
    /// `s->io_open(s, &pb, filename, AVIO_FLAG_WRITE, options)`.
    fn io_open_write(
        &mut self,
        filename: &str,
        options: Option<&AVDictionary>,
    ) -> Result<Box<dyn AvioWrite>, i32>;
    /// `s->io_open(s, &pb, filename, AVIO_FLAG_READ, NULL)` (find_index_range).
    fn io_open_read(&mut self, filename: &str) -> Result<Box<dyn AvioRead>, i32>;
    /// `ffurl_delete(filename)`.
    fn delete(&mut self, filename: &str) -> i32;
    /// `ff_rename(oldname, newname, logctx)`.
    fn rename(&mut self, oldname: &str, newname: &str) -> i32;
}

/// `avio_printf` on an [`AvioWrite`] sink. Returns the formatted length or a
/// negative error code from the sink (C latches write errors in the context).
fn avio_printf<W: AvioWrite + ?Sized>(io: &mut W, args: fmt::Arguments<'_>) -> i32 {
    let text = format!("{args}");
    match io.avio_write(text.as_bytes()) {
        Ok(n) => n as i32,
        Err(e) => e,
    }
}

/// `get_format_str`.
#[must_use]
pub fn get_format_str(segment_type: i32) -> Option<&'static str> {
    match segment_type {
        SEGMENT_TYPE_MP4 => Some("mp4"),
        SEGMENT_TYPE_WEBM => Some("webm"),
        _ => None,
    }
}

/// `get_extension_str`.
#[must_use]
pub fn get_extension_str(segment_type: i32, single_file: i32) -> Option<&'static str> {
    match segment_type {
        SEGMENT_TYPE_MP4 => Some(if single_file != 0 { "mp4" } else { "m4s" }),
        SEGMENT_TYPE_WEBM => Some("webm"),
        _ => None,
    }
}

/// `select_segment_type`.
#[must_use]
pub fn select_segment_type(segment_type: i32, codec_id: i32) -> i32 {
    if segment_type == SEGMENT_TYPE_AUTO {
        if codec_id == AV_CODEC_ID_OPUS
            || codec_id == AV_CODEC_ID_VORBIS
            || codec_id == AV_CODEC_ID_VP8
            || codec_id == AV_CODEC_ID_VP9
        {
            return SEGMENT_TYPE_WEBM;
        }
        return SEGMENT_TYPE_MP4;
    }
    segment_type
}

/// `get_hls_playlist_name`.
#[must_use]
pub fn get_hls_playlist_name(base_url: Option<&str>, id: i32) -> String {
    match base_url {
        Some(base) => format!("{base}media_{id}.m3u8"),
        None => format!("media_{id}.m3u8"),
    }
}

/// `get_start_index_number`.
#[must_use]
pub fn get_start_index_number(os: &OutputStream, window_size: i32) -> (i32, i32) {
    let mut start_index = 0;
    let mut start_number = 1;
    if window_size != 0 {
        start_index = (os.nb_segments - window_size).max(0);
        start_number = (os.segment_index - window_size).max(1);
    }
    (start_index, start_number)
}

/// `ff_is_http_proto` (url.h): true for the network protocols dashenc guards
/// on. Only the prefix check is modelled (no network IO).
#[must_use]
pub fn is_http_proto(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("ftp://")
        || lower.starts_with("rtmp://")
        || lower.starts_with("rtmpt://")
        || lower.starts_with("rtsp://")
        || lower.starts_with("rtp://")
        || lower.starts_with("srt://")
        || lower.starts_with("tcp://")
        || lower.starts_with("udp://")
}

/// `avio_find_protocol_name` restricted to the protocols this port models:
/// a URL without a scheme (or with `file:`) is the file protocol; network
/// schemes return their own name so `use_rename` stays false like upstream.
#[must_use]
pub fn dash_find_protocol_name(url: &str) -> Option<&'static str> {
    if let Some(idx) = url.find(':') {
        let scheme = url[..idx].to_ascii_lowercase();
        let mut chars = scheme.chars();
        let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphabetic());
        let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.');
        if first_ok && rest_ok {
            return match scheme.as_str() {
                "file" => Some("file"),
                "http" => Some("http"),
                "https" => Some("https"),
                "ftp" => Some("ftp"),
                "pipe" => Some("pipe"),
                "data" => Some("data"),
                "crypto" => Some("crypto"),
                "mem" => Some("mem"),
                _ => Some("unknown"),
            };
        }
        None
    } else {
        Some("file")
    }
}

/// `xmlescape`: `av_escape(..., AV_ESCAPE_MODE_XML, XML_SINGLE_QUOTES |
/// XML_DOUBLE_QUOTES)`. The Rust `av_escape` is infallible (the C NULL return
/// is OOM-only).
#[must_use]
pub fn xmlescape(s: &str) -> String {
    av_escape(
        s,
        None,
        AVEscapeMode::Xml,
        AV_ESCAPE_FLAG_XML_SINGLE_QUOTES | AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES,
    )
}

/// Days-since-epoch to civil date (Howard Hinnant's algorithm, as in
/// `hlsplaylist.rs`). Returns `(year, month 1..=12, day)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// `gmtime_r` analogue: seconds since the epoch to UTC broken-down time.
/// Returns `None` when the year does not fit the C `int` (gmtime_r NULL).
fn gmtime_utc(time_s: i64) -> Option<(i64, u32, u32, u32, u32, u32)> {
    let days = time_s.div_euclid(86_400);
    let secs = time_s.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    if y < i64::from(i32::MIN) || y > i64::from(i32::MAX) {
        return None;
    }
    Some((
        y,
        m,
        d,
        (secs / 3600) as u32,
        ((secs % 3600) / 60) as u32,
        (secs % 60) as u32,
    ))
}

/// `write_time` (dashenc.c): `PT<h>H<m>M<s>.<f>S` in AV_TIME_BASE units.
fn write_time(out: &mut dyn AvioWrite, time: i64) {
    // C: int seconds = time / AV_TIME_BASE; (i64 division truncated into int)
    let seconds = (time / AV_TIME_BASE) as i32;
    let fractions = (time % AV_TIME_BASE) as i32;
    let minutes = seconds / 60;
    let hours = minutes / 60;
    let seconds = seconds % 60;
    let minutes = minutes % 60;
    let _ = avio_printf(out, format_args!("PT"));
    if hours != 0 {
        let _ = avio_printf(out, format_args!("{hours}H"));
    }
    if hours != 0 || minutes != 0 {
        let _ = avio_printf(out, format_args!("{minutes}M"));
    }
    let _ = avio_printf(
        out,
        format_args!("{seconds}.{}S", fractions / (AV_TIME_BASE as i32 / 10)),
    );
}

/// `format_date` (dashenc.c): `%Y-%m-%dT%H:%M:%S.mmmZ` in UTC. Empty string
/// when gmtime_r would return NULL.
#[must_use]
pub fn format_date(time_us: i64) -> String {
    let time_ms = time_us / 1000;
    let time_s = time_ms / 1000;
    let millisec = time_ms - time_s.wrapping_mul(1000);
    let Some((y, m, d, hh, mm, ss)) = gmtime_utc(time_s) else {
        return String::new();
    };
    // strftime(buf, size, "%Y-%m-%dT%H:%M:%S", ptm)
    let base = format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}");
    // snprintf(buf + len, size - len, ".%03dZ", millisec)
    format!("{base}.{millisec:03}Z")
}

/// `dict_copy_entry`: copy the first case-insensitive `key` match from the
/// stream metadata `Vec` into `dst` with `AV_DICT_DONT_OVERWRITE`.
fn dict_copy_entry(dst: &mut Option<AVDictionary>, src: &[(String, String)], key: &str) -> i32 {
    if let Some((_, v)) = src.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
        av_dict_set(dst, Some(key), Some(v), AV_DICT_DONT_OVERWRITE);
    }
    0
}

/// `add_segment` (dashenc.c).
fn add_segment(
    os: &mut OutputStream,
    file: &str,
    time: i64,
    duration: i64,
    start_pos: i64,
    range_length: i32,
    index_length: i32,
    next_exp_index: i32,
) -> i32 {
    if os.nb_segments >= os.segments_size {
        os.segments_size = (os.segments_size + 1) * 2;
        os.segments.reserve(os.segments_size as usize);
    }
    let mut seg = Segment::default();
    // av_strlcpy(seg->file, file, sizeof(seg->file))
    seg.file = file.to_string();
    seg.time = time;
    seg.duration = duration;
    if seg.time < 0 {
        // If pts<0, it is expected to be cut away with an edit list
        seg.duration += seg.time;
        seg.time = 0;
    }
    seg.start_pos = start_pos;
    seg.range_length = range_length;
    seg.index_length = index_length;
    os.segments.push(seg);
    os.nb_segments += 1;
    os.segment_index += 1;
    // correcting the segment index if it has fallen behind the expected value
    if os.segment_index < next_exp_index {
        os.segment_index = next_exp_index;
    }
    0
}

/// `flush_dynbuf` (dashenc.c). Returns the segment `range_length`.
fn flush_dynbuf(os: &mut OutputStream, single_file: bool) -> Result<i32, i32> {
    let Some(ctx) = os.ctx.as_mut() else {
        return Err(AVERROR_EINVAL);
    };
    // flush
    ctx.muxer.write_frame(None)?;
    ctx.muxer.flush();

    if !single_file {
        // write out to file
        let buffer = ctx.muxer.close_dyn_buf();
        let range_length = buffer.len() as i32;
        if let Some(out) = os.out.as_mut() {
            let written_len = os.written_len.max(0) as usize;
            if written_len <= buffer.len() {
                let _ = out.avio_write(&buffer[written_len..]);
            }
        }
        os.written_len = 0;
        // re-open buffer
        ctx.muxer.open_dyn_buf()?;
        Ok(range_length)
    } else {
        let range_length = (ctx.muxer.tell() - os.pos) as i32;
        Ok(range_length)
    }
}

/// `set_http_options` (dashenc.c).
fn set_http_options(options: &mut Option<AVDictionary>, c: &DASHContext) {
    if let Some(method) = &c.method {
        av_dict_set(options, Some("method"), Some(method), 0);
    }
    av_dict_copy(options, c.http_opts.as_ref(), 0);
    if let Some(user_agent) = &c.user_agent {
        av_dict_set(options, Some("user_agent"), Some(user_agent), 0);
    }
    if c.http_persistent != 0 {
        av_dict_set_int(options, Some("multiple_requests"), 1, 0);
    }
    if c.timeout >= 0 {
        av_dict_set_int(options, Some("timeout"), c.timeout, 0);
    }
}

/// `handle_io_open_error` (dashenc.c). Takes the `ignore_io_errors` field
/// directly so callers can read it without aliasing a live `OutputStream`
/// borrow of the same `DASHContext`.
fn handle_io_open_error(ignore_io_errors: i32, err: i32, _url: &str) -> i32 {
    if ignore_io_errors != 0 {
        0
    } else {
        err
    }
}

/// `set_http_options` field reads, inlined at call sites that hold a live
/// `OutputStream` / `AdaptationSet` borrow of the same `DASHContext`.
#[allow(clippy::too_many_arguments)]
fn set_http_options_fields(
    options: &mut Option<AVDictionary>,
    method: Option<&str>,
    http_opts: Option<&AVDictionary>,
    user_agent: Option<&str>,
    http_persistent: i32,
    timeout: i64,
) {
    if let Some(method) = method {
        av_dict_set(options, Some("method"), Some(method), 0);
    }
    av_dict_copy(options, http_opts, 0);
    if let Some(user_agent) = user_agent {
        av_dict_set(options, Some("user_agent"), Some(user_agent), 0);
    }
    if http_persistent != 0 {
        av_dict_set_int(options, Some("multiple_requests"), 1, 0);
    }
    if timeout >= 0 {
        av_dict_set_int(options, Some("timeout"), timeout, 0);
    }
}

/// `find_index_range` (dashenc.c): open `full_path`, seek to `pos`, read 8
/// bytes and return the `sidx` box size when present (else 0).
fn find_index_range(io: &mut dyn DashIo, full_path: &str, pos: i64) -> i32 {
    let Ok(mut pb) = io.io_open_read(full_path) else {
        return 0;
    };
    if pb.avio_seek(pos, 0) != Ok(pos) {
        return 0;
    }
    let mut buf = [0u8; 8];
    let ret = pb.avio_read(&mut buf).unwrap_or(0) as i32;
    if ret < 8 {
        return 0;
    }
    if av_rl32(&buf[4..]) != u32::from_le_bytes(*b"sdix") {
        // MKTAG('s','i','d','x') little endian
        return 0;
    }
    av_rb32(&buf[0..]) as i32
}

/// `update_stream_extradata` (dashenc.c): copy AV_PKT_DATA_NEW_EXTRADATA into
/// the inner stream's codec parameters and rebuild `codec_str`.
fn update_stream_extradata(
    os: &mut OutputStream,
    pkt: &AVPacket,
    frame_rate: &AVRational,
) -> Result<(), i32> {
    let Some(ctx) = os.ctx.as_mut() else {
        return Ok(());
    };
    let Some(st) = ctx.streams.first_mut() else {
        return Ok(());
    };
    if !st.codecpar.extradata.is_empty() {
        return Ok(());
    }
    let extradata_size = pkt
        .side_data
        .iter()
        .find(|sd| sd.0 == AV_PKT_DATA_NEW_EXTRADATA as i32)
        .map_or(0, |sd| sd.1.len());
    if extradata_size == 0 {
        return Ok(());
    }
    let extradata = av_packet_get_side_data(pkt, AV_PKT_DATA_NEW_EXTRADATA as i32)
        .unwrap_or(&[])
        .to_vec();
    // ff_alloc_extradata + memcpy
    st.codecpar.extradata = extradata;
    let mut buffer = AVBPrint::default();
    buffer.av_bprint_init_for_buffer(100);
    let _ = rustmpeg_format_core::codecstring::ff_make_codec_str(
        &st.codecpar,
        Some(frame_rate),
        &mut buffer,
    );
    os.codec_str = buffer.to_string_lossy();
    Ok(())
}

/// `dash_parse_prft` (dashenc.c).
fn dash_parse_prft(c: &mut DASHContext, pkt: &mut AVPacket) -> Result<(), i32> {
    let si = pkt.stream_index as usize;
    let existing = pkt
        .side_data
        .iter()
        .find(|sd| sd.0 == AV_PKT_DATA_PRFT as i32)
        .map(|sd| &sd.1);
    let prft = match existing {
        Some(b) if b.len() == AV_PRODUCER_REFERENCE_TIME_SIZE => {
            let p = prft_from_bytes(b);
            if p.flags == 0 || p.flags == 24 {
                Some(p)
            } else {
                None
            }
        }
        _ => None,
    };
    let prft = match prft {
        Some(p) => p,
        None => {
            // No encoder generated or user provided capture time
            // AVProducerReferenceTime side data. Instead of letting the mov
            // muxer generate one, do it here so we can also use it for the
            // manifest.
            let data = av_packet_new_side_data(
                pkt,
                AV_PKT_DATA_PRFT as i32,
                AV_PRODUCER_REFERENCE_TIME_SIZE,
            )
            .ok_or(AVERROR_ENOMEM)?;
            let wallclock = av_gettime();
            data[0..8].copy_from_slice(&wallclock.to_le_bytes());
            data[8..12].copy_from_slice(&24i32.to_le_bytes());
            AVProducerReferenceTime { wallclock, flags: 24 }
        }
    };
    let os = &mut c.streams[si];
    if os.first_pts == AV_NOPTS_VALUE {
        os.producer_reference_time = prft;
        if c.target_latency_refid < 0 {
            c.target_latency_refid = pkt.stream_index;
        }
    }
    Ok(())
}

/// `strcspn(s, accept)`: length of the initial segment of `s` consisting of
/// bytes NOT in `accept`.
fn strcspn(s: &str, accept: &str) -> usize {
    s.bytes()
        .position(|b| accept.as_bytes().contains(&b))
        .unwrap_or(s.len())
}

/// `strtol(s, &end, 10)` returning `Some(i32)` only when at least one digit
/// was consumed (C `id_str == end_str` is the no-digit case). Saturating i64
/// parse truncated to i32 like the C `long` -> `int` assignment.
fn c_strtol(s: &str, base: u32) -> Option<i32> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut val: i64 = 0;
    while i < bytes.len() {
        let d = (bytes[i] as char).to_digit(base);
        if d.is_none() {
            break;
        }
        val = val.saturating_mul(base as i64).saturating_add(d.unwrap() as i64);
        i += 1;
    }
    if i == digits_start {
        return None;
    }
    let v = if neg { -val } else { val };
    Some(v as i32)
}

/// `ff_dash_fill_tmpl_params` (dash.c) identifier kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TmplId {
    Undefined,
    Escape,
    RepId,
    Number,
    Bandwidth,
    Time,
}

/// `dash_read_tmpl_id` (dash.c): parse the identifier at `start` (a '$'),
/// returning its kind, the optional `%0[width]` zero-pad width and the
/// position just past the identifier.
fn dash_read_tmpl_id(tmpl: &str, start: usize) -> (TmplId, Option<u32>, usize) {
    let b = tmpl.as_bytes();
    let rest = &tmpl[start..];
    if rest.starts_with("$$") {
        return (TmplId::Escape, None, start + 2);
    }
    if rest.starts_with("$RepresentationID$") {
        return (TmplId::RepId, None, start + "$RepresentationID$".len());
    }
    let (id, prefix) = if rest.starts_with("$Number") {
        (TmplId::Number, "$Number")
    } else if rest.starts_with("$Bandwidth") {
        (TmplId::Bandwidth, "$Bandwidth")
    } else if rest.starts_with("$Time") {
        (TmplId::Time, "$Time")
    } else {
        return (TmplId::Undefined, None, start + 1);
    };
    let after = start + prefix.len();
    if after < b.len() && b[after] == b'$' {
        // no dash format-tag
        return (id, None, after + 1);
    }
    // only tolerate single-digit width-field: "%0" digit "d$"
    if rest[prefix.len()..].starts_with("%0") {
        let wstart = after + 2;
        if wstart < b.len() && b[wstart].is_ascii_digit() && tmpl[wstart + 1..].starts_with("d$") {
            let w = u32::from(b[wstart] - b'0');
            return (id, Some(w), wstart + 3);
        }
    }
    (TmplId::Undefined, None, start + 1)
}

/// `ff_dash_fill_tmpl_params` (dash.c) with the 1024-byte destination buffer
/// dashenc uses (`sizeof(os->filename)`).
#[must_use]
pub fn fill_tmpl_params(
    tmpl: &str,
    representation_id: i32,
    number: i32,
    bandwidth: i32,
    time: i64,
) -> String {
    fill_tmpl_params_sized(tmpl, 1024, representation_id, number, bandwidth, time)
}

/// `ff_dash_fill_tmpl_params` with an explicit destination buffer size.
#[must_use]
pub fn fill_tmpl_params_sized(
    template: &str,
    buffer_size: usize,
    rep_id: i32,
    number: i32,
    bit_rate: i32,
    time: i64,
) -> String {
    if buffer_size == 0 {
        return String::new();
    }
    let bytes = template.as_bytes();
    let mut dst: Vec<u8> = Vec::new();
    let mut t_cur = 0usize;
    while dst.len() < buffer_size - 1 && t_cur < bytes.len() {
        // copy over everything up to the first '$' character
        let t_next = bytes[t_cur..].iter().position(|&b| b == b'$').map(|p| t_cur + p);
        match t_next {
            Some(pos) => {
                let num_copy = (pos - t_cur).min(buffer_size - dst.len() - 1);
                dst.extend_from_slice(&bytes[t_cur..t_cur + num_copy]);
                t_cur = pos;
            }
            None => {
                // no more DASH identifiers to substitute - copy the rest
                let num_copy = (bytes.len() - t_cur).min(buffer_size - dst.len() - 1);
                dst.extend_from_slice(&bytes[t_cur..t_cur + num_copy]);
                break;
            }
        }
        if dst.len() >= buffer_size - 1 || t_cur >= bytes.len() {
            break;
        }
        // t_cur points at '$'
        let (id_type, width, t_next) = dash_read_tmpl_id(template, t_cur);
        let formatted: String = match id_type {
            TmplId::Escape => "$".to_string(),
            TmplId::RepId => format_i64_width(i64::from(rep_id), width),
            TmplId::Number => format_i64_width(i64::from(number), width),
            TmplId::Bandwidth => format_i64_width(i64::from(bit_rate), width),
            TmplId::Time => format_i64_width(time, width),
            TmplId::Undefined => "$".to_string(),
        };
        let n = formatted.len();
        let take = n.min(buffer_size - dst.len() - 1);
        dst.extend_from_slice(&formatted.as_bytes()[..take]);
        let t_cur_next = if id_type == TmplId::Undefined {
            t_cur + 1
        } else {
            t_next
        };
        t_cur = t_cur_next;
    }
    String::from_utf8_lossy(&dst).into_owned()
}

/// `snprintf("%d" | "%0Nd", value)` decimal formatting (zero-pad width).
fn format_i64_width(value: i64, width: Option<u32>) -> String {
    match width {
        Some(w) => {
            let w = w as usize;
            format!("{value:0w$}")
        }
        None => value.to_string(),
    }
}

/// `dashenc_delete_file` (dashenc.c).
fn dashenc_delete_file(c: &DASHContext, io: &mut dyn DashIo, filename: &str) {
    if is_http_proto(filename) {
        // HTTP DELETE path: not modelled (no network protocols).
        let _ = c;
        return;
    }
    let res = io.delete(filename);
    if res < 0 {
        // av_log(... "failed to delete %s: %s\n" ...)
    }
}

/// `dashenc_delete_segment_file` (dashenc.c).
fn dashenc_delete_segment_file(c: &DASHContext, io: &mut dyn DashIo, file: &str) {
    let filename = format!("{}{}", c.dirname, file);
    dashenc_delete_file(c, io, &filename);
}

/// `dashenc_delete_media_segments` (dashenc.c).
fn dashenc_delete_media_segments(c: &mut DASHContext, io: &mut dyn DashIo, i: usize, remove_count: i32) {
    let dirname = c.dirname.clone();
    let rc = remove_count.max(0) as usize;
    let os = &mut c.streams[i];
    for seg in os.segments.drain(0..rc.min(os.segments.len())) {
        // dashenc_delete_segment_file(s, os->segments[i]->file)
        let filename = format!("{dirname}{}", seg.file);
        if !is_http_proto(&filename) {
            let _ = io.delete(&filename);
        }
    }
    os.nb_segments -= remove_count;
}

/// `write_styp` (dashenc.c): the 24-byte `styp` box prefixed to every mp4
/// media segment, written straight into the inner dyn buffer.
fn write_styp(muxer: &mut dyn DashSegmentMuxer) -> Result<(), i32> {
    muxer.write_raw(&24u32.to_be_bytes())?;
    muxer.write_raw(b"styp")?;
    muxer.write_raw(b"msdh")?;
    muxer.write_raw(&0u32.to_be_bytes())?; /* minor */
    muxer.write_raw(b"msdh")?;
    muxer.write_raw(b"msix")?;
    Ok(())
}

// ---------------------------------------------------------------------------
// File / memory IO backends
// ---------------------------------------------------------------------------

/// `AVIOContext` write adapter over a `std::fs::File` (the file protocol).
pub struct FileWriteIo {
    file: File,
}

impl FileWriteIo {
    fn open(path: &str) -> Result<Self, i32> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => AVERROR_ENOENT,
                std::io::ErrorKind::PermissionDenied => -13, // EACCES
                _ => AVERROR_EIO,
            })?;
        Ok(Self { file })
    }
}

impl AvioWrite for FileWriteIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        self.file
            .write_all(data)
            .map(|_| data.len())
            .map_err(|_| AVERROR_EIO)
    }
    fn avio_flush(&mut self) -> Result<(), i32> {
        self.file.flush().map_err(|_| AVERROR_EIO)
    }
    fn avio_tell(&mut self) -> i64 {
        self.file
            .stream_position()
            .map(|p| p as i64)
            .unwrap_or(-1)
    }
}

impl Drop for FileWriteIo {
    fn drop(&mut self) {
        let _ = self.file.flush();
    }
}

/// In-memory write adapter writing through to a shared map (so dropping the
/// box is enough to commit; mirrors the C close-then-rename dance).
#[derive(Clone)]
pub struct MemWriteIo {
    files: Rc<RefCell<HashMap<String, Vec<u8>>>>,
    filename: String,
}

impl AvioWrite for MemWriteIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        if let Some(entry) = self.files.borrow_mut().get_mut(&self.filename) {
            entry.extend_from_slice(data);
        }
        Ok(data.len())
    }
    fn avio_flush(&mut self) -> Result<(), i32> {
        Ok(())
    }
    fn avio_tell(&mut self) -> i64 {
        self.files
            .borrow()
            .get(&self.filename)
            .map_or(0, |v| v.len() as i64)
    }
}

/// In-memory read adapter (whole file cloned out at open).
pub struct MemReadIo {
    data: Vec<u8>,
    pos: usize,
}

impl AvioRead for MemReadIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            buf[n] = b;
            n += 1;
            if b == b'\n' {
                break;
            }
        }
        Ok(n)
    }
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let base: i64 = match whence & !0x8000 {
            0 => 0,
            1 => self.pos as i64,
            2 => self.data.len() as i64,
            _ => return Err(AVERROR_EINVAL),
        };
        let target = base.checked_add(offset).ok_or(AVERROR_EINVAL)?;
        if target < 0 {
            return Err(AVERROR_EINVAL);
        }
        self.pos = target as usize;
        Ok(target)
    }
    fn avio_tell(&mut self) -> i64 {
        self.pos as i64
    }
    fn avio_size(&self) -> i64 {
        self.data.len() as i64
    }
    fn avio_eof(&self) -> bool {
        self.pos >= self.data.len()
    }
}

/// `DashIo` over the real filesystem (`std::fs`).
#[derive(Debug, Default)]
pub struct StdDashIo;

impl StdDashIo {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl DashIo for StdDashIo {
    fn io_open_write(
        &mut self,
        filename: &str,
        _options: Option<&AVDictionary>,
    ) -> Result<Box<dyn AvioWrite>, i32> {
        Ok(Box::new(FileWriteIo::open(filename)?))
    }
    fn io_open_read(&mut self, filename: &str) -> Result<Box<dyn AvioRead>, i32> {
        rustmpeg_format_core::avio::FileIo::open(filename)
            .map(|f| Box::new(f) as Box<dyn AvioRead>)
            .map_err(|_| AVERROR_ENOENT)
    }
    fn delete(&mut self, filename: &str) -> i32 {
        match std::fs::remove_file(filename) {
            Ok(()) => 0,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => AVERROR_ENOENT,
            Err(_) => AVERROR_EIO,
        }
    }
    fn rename(&mut self, oldname: &str, newname: &str) -> i32 {
        if oldname == newname {
            return 0;
        }
        match std::fs::rename(oldname, newname) {
            Ok(()) => 0,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => AVERROR_ENOENT,
            Err(_) => AVERROR_EIO,
        }
    }
}

/// `DashIo` over an in-memory file map (oracle tests, fully offline).
#[derive(Debug, Default, Clone)]
pub struct MemDashIo {
    files: Rc<RefCell<HashMap<String, Vec<u8>>>>,
}

impl MemDashIo {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// The map content (for assertions).
    #[must_use]
    pub fn files(&self) -> Rc<RefCell<HashMap<String, Vec<u8>>>> {
        Rc::clone(&self.files)
    }
    /// Read a whole file from the map.
    #[must_use]
    pub fn read(&self, filename: &str) -> Option<Vec<u8>> {
        self.files.borrow().get(filename).cloned()
    }
}

impl DashIo for MemDashIo {
    fn io_open_write(
        &mut self,
        filename: &str,
        _options: Option<&AVDictionary>,
    ) -> Result<Box<dyn AvioWrite>, i32> {
        self.files
            .borrow_mut()
            .insert(filename.to_string(), Vec::new());
        Ok(Box::new(MemWriteIo {
            files: Rc::clone(&self.files),
            filename: filename.to_string(),
        }))
    }
    fn io_open_read(&mut self, filename: &str) -> Result<Box<dyn AvioRead>, i32> {
        match self.files.borrow().get(filename) {
            Some(data) => Ok(Box::new(MemReadIo {
                data: data.clone(),
                pos: 0,
            })),
            None => Err(AVERROR_ENOENT),
        }
    }
    fn delete(&mut self, filename: &str) -> i32 {
        if self.files.borrow_mut().remove(filename).is_some() {
            0
        } else {
            AVERROR_ENOENT
        }
    }
    fn rename(&mut self, oldname: &str, newname: &str) -> i32 {
        if oldname == newname {
            return 0;
        }
        let mut map = self.files.borrow_mut();
        match map.remove(oldname) {
            Some(data) => {
                map.insert(newname.to_string(), data);
                0
            }
            None => AVERROR_ENOENT,
        }
    }
}

/// The default [`DashSegmentMuxerFactory`]: always succeeds with a
/// [`NullSegmentMuxer`] (the real mp4/webm muxers live in other crates).
#[derive(Debug, Default)]
pub struct NullSegmentMuxerFactory;

impl NullSegmentMuxerFactory {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl DashSegmentMuxerFactory for NullSegmentMuxerFactory {
    fn create(&mut self, _format_name: &'static str) -> Result<Box<dyn DashSegmentMuxer>, i32> {
        Ok(Box::new(NullSegmentMuxer::new()))
    }
}

/// A segment muxer that concatenates packet payloads into a dyn buffer. It
/// lets the whole dashenc state machine run but produces no real mp4/webm
/// atoms (documented limit): segment bytes and every size-dependent manifest
/// field differ from upstream.
#[derive(Default)]
pub struct NullSegmentMuxer {
    buf: Vec<u8>,
    /// single_file mode: the attached file pb (writes go straight through).
    pb: Option<Box<dyn AvioWrite>>,
    /// Tracked position of `pb` (avio_tell needs &mut).
    pb_pos: i64,
}

impl fmt::Debug for NullSegmentMuxer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NullSegmentMuxer")
            .field("buf_len", &self.buf.len())
            .field("pb_attached", &self.pb.is_some())
            .finish_non_exhaustive()
    }
}

impl NullSegmentMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl DashSegmentMuxer for NullSegmentMuxer {
    fn init_output(&mut self, _opts: &AVDictionary) -> Result<(), i32> {
        Ok(())
    }
    fn write_header(&mut self) -> Result<(), i32> {
        Ok(())
    }
    fn write_frame(&mut self, pkt: Option<&AVPacket>) -> Result<(), i32> {
        if let Some(p) = pkt {
            if let Some(pb) = self.pb.as_mut() {
                let n = pb.avio_write(p.data())?;
                self.pb_pos += n as i64;
            } else {
                self.buf.extend_from_slice(p.data());
            }
        }
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<(), i32> {
        Ok(())
    }
    fn tell(&self) -> i64 {
        if self.pb.is_some() {
            self.pb_pos
        } else {
            self.buf.len() as i64
        }
    }
    fn flush(&mut self) {
        if let Some(pb) = self.pb.as_mut() {
            let _ = pb.avio_flush();
        }
    }
    fn dyn_buf(&self) -> &[u8] {
        &self.buf
    }
    fn close_dyn_buf(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }
    fn open_dyn_buf(&mut self) -> Result<(), i32> {
        self.buf.clear();
        Ok(())
    }
    fn write_raw(&mut self, data: &[u8]) -> Result<(), i32> {
        if let Some(pb) = self.pb.as_mut() {
            let n = pb.avio_write(data)?;
            self.pb_pos += n as i64;
        } else {
            self.buf.extend_from_slice(data);
        }
        Ok(())
    }
    fn attach_pb(&mut self, pb: Box<dyn AvioWrite>) -> Result<(), i32> {
        self.pb = Some(pb);
        self.pb_pos = 0;
        Ok(())
    }
    fn close_pb(&mut self) -> Result<(), i32> {
        if let Some(mut pb) = self.pb.take() {
            let _ = pb.avio_flush();
        }
        self.pb_pos = 0;
        Ok(())
    }
}

/// The DASH muxer (`ff_dash_muxer`). Carries the [`DASHContext`] private
/// state plus the outer-`AVFormatContext` fields the local model lacks
/// (`avoid_negative_ts`, `strict_std_compliance`) and the [`DashIo`] backend.
pub struct DashMuxer {
    /// `DASHContext *c` (the C `s->priv_data`).
    pub c: DASHContext,
    /// `s->avoid_negative_ts` (default `AVFMT_AVOID_NEG_TS_AUTO`).
    pub avoid_negative_ts: i32,
    /// `s->strict_std_compliance` (default `FF_COMPLIANCE_NORMAL`).
    pub strict_std_compliance: i32,
    /// `s->io_open` / `ff_format_io_close` / `ff_rename` / `ffurl_delete`.
    pub io: Box<dyn DashIo>,
    /// Parser registry for `frag_type=pframes` / trick mode (default empty).
    pub parsers: ParserRegistry,
    /// Segment-muxer factory (default [`NullSegmentMuxerFactory`]).
    pub muxer_factory: Box<dyn DashSegmentMuxerFactory>,
    /// True once `dash_init` has run (the C `.init` callback).
    initialized: bool,
}

impl fmt::Debug for DashMuxer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DashMuxer")
            .field("c", &self.c)
            .field("avoid_negative_ts", &self.avoid_negative_ts)
            .field("strict_std_compliance", &self.strict_std_compliance)
            .finish_non_exhaustive()
    }
}

impl Default for DashMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl DashMuxer {
    /// `avformat_alloc_context` + `av_mallocz(priv_data_size)` with the
    /// AVOption defaults of the `dash` muxer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            c: DASHContext::default(),
            avoid_negative_ts: AVFMT_AVOID_NEG_TS_AUTO,
            strict_std_compliance: FF_COMPLIANCE_NORMAL as i32,
            io: Box::new(StdDashIo::new()),
            parsers: ParserRegistry::new(),
            muxer_factory: Box::new(NullSegmentMuxerFactory::new()),
            initialized: false,
        }
    }

    /// Build a muxer with an in-memory IO backend (oracle tests).
    #[must_use]
    pub fn with_mem_io() -> (Self, MemDashIo) {
        let io = MemDashIo::new();
        let mux = Self {
            io: Box::new(io.clone()),
            ..Self::new()
        };
        (mux, io)
    }

    /// The private [`DASHContext`] (the C `s->priv_data`).
    #[must_use]
    pub fn context(&self) -> &DASHContext {
        &self.c
    }
}

impl DashMuxer {
    /// `dash_init` (the C `.init` callback): option validation, adaptation
    /// set parsing and per-stream inner-context setup. Fused into
    /// `write_header` (the local `OutputFormat` trait has no separate init).
    fn dash_init(&mut self, s: &mut AVFormatContext) -> Result<(), i32> {
        // Option validation / normalization (the C reads s->strict_std_compliance,
        // carried on the muxer because the local AVFormatContext lacks it).
        {
            let c = &mut self.c;
            c.nr_of_streams_to_flush = 0;
            if c.single_file_name.is_some() {
                c.single_file = 1;
            }
            if c.single_file != 0 {
                c.use_template = 0;
            }
            if c.profile == 0 {
                return Err(AVERROR_EINVAL);
            }
            if c.lhls != 0 && self.strict_std_compliance > FF_COMPLIANCE_EXPERIMENTAL as i32 {
                return Err(AVERROR_EXPERIMENTAL);
            }
            if c.lhls != 0 && c.streaming == 0 {
                c.streaming = 1;
            }
            if c.lhls != 0 && c.hls_playlist == 0 {
                c.hls_playlist = 1;
            }
            if c.ldash != 0 && c.streaming == 0 {
                c.streaming = 1;
            }
            if c.target_latency != 0 && c.streaming == 0 {
                c.target_latency = 0;
            }
            if c.global_sidx != 0 && c.single_file == 0 {
                c.global_sidx = 0;
            }
            if c.global_sidx != 0 && c.streaming != 0 {
                c.global_sidx = 0;
            }
            if c.frag_type == FRAG_TYPE_NONE && c.streaming != 0 {
                c.frag_type = FRAG_TYPE_EVERY_FRAME;
            }
            if c.write_prft < 0 {
                c.write_prft = c.ldash;
            }
            if c.write_prft != 0 && c.utc_timing_url.is_none() {
                c.write_prft = 0;
            }
            if c.write_prft != 0 && c.streaming == 0 {
                c.write_prft = 0;
            }
            if c.target_latency != 0 && c.write_prft == 0 {
                c.target_latency = 0;
            }
            if av_cmp_q(c.max_playback_rate, c.min_playback_rate) < 0 {
                c.min_playback_rate = AVRational::new(1, 1);
                c.max_playback_rate = AVRational::new(1, 1);
            }
        }

        // av_strlcpy(c->dirname, s->url, sizeof(c->dirname));
        // ptr = strrchr(c->dirname, '/');  (forward slash only, like C)
        let basename: String;
        {
            let c = &mut self.c;
            c.dirname = s.url.clone();
            if let Some(ptr) = c.dirname.rfind('/') {
                basename = c.dirname[ptr + 1..].to_string();
                c.dirname.truncate(ptr + 1);
            } else {
                c.dirname.clear();
                basename = s.url.clone();
            }
        }
        // ptr = strrchr(basename, '.'); if (ptr) *ptr = '\0';
        let basename = match basename.rfind('.') {
            Some(ptr) => basename[..ptr].to_string(),
            None => basename,
        };

        // c->streams = av_mallocz(sizeof(*c->streams) * s->nb_streams);
        self.c.streams = (0..s.streams.len()).map(|_| OutputStream::default()).collect();

        self.parse_adaptation_sets(s)?;
        self.init_segment_types(s)?;

        for i in 0..s.streams.len() {
            let c = &mut self.c;
            let as_idx = (c.streams[i].as_idx - 1) as usize;
            let os = &mut c.streams[i];
            let as_set = &mut c.as_sets[as_idx];

            os.bit_rate = s.streams[i].codecpar.bit_rate as i32;
            if os.bit_rate == 0 && self.strict_std_compliance >= FF_COMPLIANCE_STRICT as i32 {
                return Err(AVERROR_EINVAL);
            }

            // copy AdaptationSet language and role from stream metadata
            dict_copy_entry(&mut as_set.metadata, &s.streams[i].metadata, "language");
            dict_copy_entry(&mut as_set.metadata, &s.streams[i].metadata, "role");

            if let Some(init_seg_name) = c.init_seg_name.clone() {
                os.init_seg_name =
                    av_strireplace(&init_seg_name, "$ext$", os.extension_name.unwrap_or(""));
            }
            if let Some(media_seg_name) = c.media_seg_name.clone() {
                os.media_seg_name =
                    av_strireplace(&media_seg_name, "$ext$", os.extension_name.unwrap_or(""));
            }
            if let Some(single_file_name) = c.single_file_name.clone() {
                os.single_file_name =
                    av_strireplace(&single_file_name, "$ext$", os.extension_name.unwrap_or(""));
            }

            if os.segment_type == SEGMENT_TYPE_WEBM {
                let single_file = c.single_file != 0;
                let init_ok = single_file
                    || os.init_seg_name
                        .as_deref()
                        .is_some_and(|n| rustmpeg_format_core::format::av_match_ext(Some(n), "webm") != 0);
                let media_ok = single_file
                    || os.media_seg_name
                        .as_deref()
                        .is_some_and(|n| rustmpeg_format_core::format::av_match_ext(Some(n), "webm") != 0);
                let single_ok = !single_file
                    || os.single_file_name
                        .as_deref()
                        .is_some_and(|n| rustmpeg_format_core::format::av_match_ext(Some(n), "webm") != 0);
                if !init_ok || !media_ok || !single_ok {
                    // One or many segment file names doesn't end with .webm.
                }
                if c.streaming != 0 {
                    // Streaming not supported as matroskaenc buffers internally
                    c.streaming = 0;
                }
            }

            // os->ctx = ctx = avformat_alloc_context();
            let format_name = os.format_name.expect("init_segment_types set format_name");
            let muxer = self
                .muxer_factory
                .create(format_name)
                .map_err(|_| AVERROR_MUXER_NOT_FOUND)?;
            let mut ctx = DashInnerCtx::new(
                format_name,
                &s.streams[i].codecpar,
                s.streams[i].time_base,
                s.streams[i].avg_frame_rate,
                s.streams[i].sample_aspect_ratio,
                muxer,
            );
            ctx.avoid_negative_ts = self.avoid_negative_ts;
            ctx.flags = s.flags;
            ctx.strict_std_compliance = self.strict_std_compliance;
            os.ctx = Some(ctx);

            // os->parser = av_parser_init(st->codecpar->codec_id);
            let codec_id = s.streams[i].codecpar.codec_id;
            os.parser = av_parser_init(&self.parsers, codec_id);
            if os.parser.is_some() {
                // os->parser_avctx = avcodec_alloc_context3(NULL);
                let mut parser_avctx = avcodec_alloc_context3(None);
                let par = &s.streams[i].codecpar;
                avcodec_parameters_to_context(&mut parser_avctx, par)?;
                os.parser_avctx = Some(parser_avctx);
                // We only want to parse frame headers
                if let Some(parser) = os.parser.as_mut() {
                    parser.flags |= PARSER_FLAG_COMPLETE_FRAMES;
                }
            }

            if c.single_file != 0 {
                if let Some(single_file_name) = os.single_file_name.clone() {
                    os.initfile = fill_tmpl_params(&single_file_name, i as i32, 0, os.bit_rate, 0);
                } else {
                    os.initfile =
                        format!("{basename}-stream{}.{}", i, os.format_name.unwrap_or(""));
                }
            } else {
                let init_seg_name = os.init_seg_name.clone().unwrap_or_default();
                os.initfile = fill_tmpl_params(&init_seg_name, i as i32, 0, os.bit_rate, 0);
            }
            let filename = format!("{}{}", c.dirname, os.initfile);

            let mut opts: Option<AVDictionary> = None;
            // set_http_options inlined: read the DASHContext fields directly so
            // the live os/as_set borrows of c.streams/c.as_sets are not aliased.
            set_http_options_fields(
                &mut opts,
                c.method.as_deref(),
                c.http_opts.as_ref(),
                c.user_agent.as_deref(),
                c.http_persistent,
                c.timeout,
            );
            let ignore_io_errors = c.ignore_io_errors;
            if c.single_file == 0 {
                // avio_open_dyn_buf(&ctx->pb)
                os.ctx.as_mut().unwrap().muxer.open_dyn_buf()?;
                // ret = s->io_open(s, &os->out, filename, AVIO_FLAG_WRITE, &opts);
                let pb = self
                    .io
                    .io_open_write(&filename, opts.as_ref())
                    .map_err(|e| handle_io_open_error(ignore_io_errors, e, &filename))?;
                os.out = Some(pb);
            } else {
                // ctx->url = av_strdup(filename)
                os.ctx.as_mut().unwrap().url = filename.clone();
                // ret = s->io_open(s, &ctx->pb, filename, AVIO_FLAG_WRITE, &opts);
                let pb = self
                    .io
                    .io_open_write(&filename, opts.as_ref())
                    .map_err(|e| handle_io_open_error(ignore_io_errors, e, &filename))?;
                os.ctx.as_mut().unwrap().muxer.attach_pb(pb)?;
            }

            av_dict_copy(&mut opts, c.format_options.as_ref(), 0);
            if as_set.seg_duration == 0 {
                as_set.seg_duration = c.seg_duration;
            }
            if as_set.frag_duration == 0 {
                as_set.frag_duration = c.frag_duration;
            }
            if as_set.frag_type < 0 {
                as_set.frag_type = c.frag_type;
            }
            os.seg_duration = as_set.seg_duration;
            os.frag_duration = as_set.frag_duration;
            os.frag_type = as_set.frag_type;

            c.max_segment_duration = c.max_segment_duration.max(as_set.seg_duration);

            if c.profile & MPD_PROFILE_DVB != 0
                && (os.seg_duration > 15_000_000 || os.seg_duration < 960_000)
            {
                return Err(AVERROR_EINVAL);
            }

            if os.frag_type == FRAG_TYPE_DURATION && os.frag_duration == 0 {
                os.frag_type = if c.streaming != 0 {
                    FRAG_TYPE_EVERY_FRAME
                } else {
                    FRAG_TYPE_NONE
                };
            }
            if os.frag_type == FRAG_TYPE_DURATION && os.frag_duration > os.seg_duration {
                return Err(AVERROR_EINVAL);
            }
            if os.frag_type == FRAG_TYPE_PFRAMES
                && (s.streams[i].codecpar.codec_type != AVMEDIA_TYPE_VIDEO || os.parser.is_none())
            {
                os.frag_type = if c.streaming != 0 {
                    FRAG_TYPE_EVERY_FRAME
                } else {
                    FRAG_TYPE_NONE
                };
            }
            if os.frag_type != FRAG_TYPE_PFRAMES && as_set.trick_idx < 0 {
                // Set this now if a parser isn't used
                os.coding_dependency = 1;
            }

            if os.segment_type == SEGMENT_TYPE_MP4 {
                if c.streaming != 0 {
                    // skip_sidx : Reduce bitrate overhead
                    // skip_trailer : Avoids growing memory usage with time
                    av_dict_set(
                        &mut opts,
                        Some("movflags"),
                        Some("+dash+delay_moov+skip_sidx+skip_trailer"),
                        AV_DICT_APPEND,
                    );
                } else if c.global_sidx != 0 {
                    av_dict_set(
                        &mut opts,
                        Some("movflags"),
                        Some("+dash+delay_moov+global_sidx+skip_trailer"),
                        AV_DICT_APPEND,
                    );
                } else {
                    av_dict_set(
                        &mut opts,
                        Some("movflags"),
                        Some("+dash+delay_moov+skip_trailer"),
                        AV_DICT_APPEND,
                    );
                }
                if os.frag_type == FRAG_TYPE_EVERY_FRAME {
                    av_dict_set(
                        &mut opts,
                        Some("movflags"),
                        Some("+frag_every_frame"),
                        AV_DICT_APPEND,
                    );
                } else {
                    av_dict_set(
                        &mut opts,
                        Some("movflags"),
                        Some("+frag_custom"),
                        AV_DICT_APPEND,
                    );
                }
                if os.frag_type == FRAG_TYPE_DURATION {
                    av_dict_set_int(&mut opts, Some("frag_duration"), os.frag_duration, 0);
                }
                if c.write_prft != 0 {
                    av_dict_set(&mut opts, Some("write_prft"), Some("wallclock"), 0);
                }
            } else {
                av_dict_set_int(&mut opts, Some("cluster_time_limit"), c.seg_duration / 1000, 0);
                av_dict_set_int(&mut opts, Some("cluster_size_limit"), 5 * 1024 * 1024, 0);
                av_dict_set_int(&mut opts, Some("dash"), 1, 0);
                av_dict_set_int(&mut opts, Some("dash_track_number"), i as i64 + 1, 0);
                av_dict_set_int(&mut opts, Some("live"), 1, 0);
            }
            // ret = avformat_init_output(ctx, &opts);
            let init_opts = opts.as_ref().cloned().unwrap_or_default();
            os.ctx
                .as_mut()
                .unwrap()
                .muxer
                .init_output(&init_opts)?;
            os.ctx_inited = true;
            os.ctx.as_mut().unwrap().muxer.flush();

            // s->streams[i]->time_base = st->time_base;
            s.streams[i].time_base = os.ctx.as_ref().unwrap().streams[0].time_base;
            // If the muxer wants to shift timestamps, request to have them
            // shifted already before being handed to this muxer.
            self.avoid_negative_ts = os.ctx.as_ref().unwrap().avoid_negative_ts;
            if s.streams[i].codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                let avg_frame_rate = s.streams[i].avg_frame_rate;
                if avg_frame_rate.num > 0 {
                    if av_cmp_q(avg_frame_rate, as_set.min_frame_rate) < 0 {
                        as_set.min_frame_rate = avg_frame_rate;
                    }
                    if av_cmp_q(as_set.max_frame_rate, avg_frame_rate) < 0 {
                        as_set.max_frame_rate = avg_frame_rate;
                    }
                } else {
                    as_set.ambiguous_frame_rate = 1;
                }

                if s.streams[i].codecpar.width > as_set.max_width {
                    as_set.max_width = s.streams[i].codecpar.width;
                }
                if s.streams[i].codecpar.height > as_set.max_height {
                    as_set.max_height = s.streams[i].codecpar.height;
                }

                let sar = if s.streams[i].sample_aspect_ratio.num != 0 {
                    s.streams[i].sample_aspect_ratio
                } else {
                    AVRational::new(1, 1)
                };
                os.sar = sar;
                let (par_num, par_den, _exact) = av_reduce(
                    i64::from(s.streams[i].codecpar.width) * i64::from(sar.num),
                    i64::from(s.streams[i].codecpar.height) * i64::from(sar.den),
                    1024 * 1024,
                );
                let par = AVRational::new(par_num, par_den);

                if as_set.par.num != 0 && av_cmp_q(par, as_set.par) != 0 {
                    // Conflicting stream aspect ratios values in Adaptation Set
                    return Err(AVERROR_EINVAL);
                }
                as_set.par = par;

                c.has_video = 1;
            }

            let mut buffer = AVBPrint::default();
            buffer.av_bprint_init_for_buffer(100);
            let _ = rustmpeg_format_core::codecstring::ff_make_codec_str(
                &s.streams[i].codecpar,
                Some(&s.streams[i].avg_frame_rate),
                &mut buffer,
            );
            os.codec_str = buffer.to_string_lossy();
            os.first_pts = AV_NOPTS_VALUE;
            os.max_pts = AV_NOPTS_VALUE;
            os.last_dts = AV_NOPTS_VALUE;
            os.segment_index = 1;

            if s.streams[i].codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                c.nr_of_streams_to_flush += 1;
            }
        }

        {
            let c = &self.c;
            if c.has_video == 0 && c.seg_duration <= 0 {
                return Err(AVERROR_EINVAL);
            }
            if c.has_video == 0 && c.frag_type == FRAG_TYPE_PFRAMES {
                // no video stream and P-frame fragmentation set
            }
        }

        self.c.nr_of_streams_flushed = 0;
        self.c.target_latency_refid = -1;

        Ok(())
    }

    /// `init_segment_types` (dashenc.c).
    fn init_segment_types(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        let c = &mut self.c;
        let mut has_mp4_streams = false;
        for i in 0..s.streams.len() {
            let segment_type =
                select_segment_type(c.segment_type_option, s.streams[i].codecpar.codec_id);
            let os = &mut c.streams[i];
            os.segment_type = segment_type;
            os.format_name = get_format_str(segment_type);
            if os.format_name.is_none() {
                return Err(AVERROR_MUXER_NOT_FOUND);
            }
            os.extension_name = get_extension_str(segment_type, c.single_file);
            if os.extension_name.is_none() {
                return Err(AVERROR_MUXER_NOT_FOUND);
            }
            has_mp4_streams |= segment_type == SEGMENT_TYPE_MP4;
        }
        if c.hls_playlist != 0 && !has_mp4_streams {
            c.hls_playlist = 0;
        }
        Ok(())
    }

    /// `parse_adaptation_sets` (dashenc.c).
    fn parse_adaptation_sets(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        let Some(p) = self.c.adaptation_sets.clone() else {
            // default: one AdaptationSet for each stream
            for i in 0..s.streams.len() {
                let ty = s.streams[i].codecpar.codec_type;
                self.add_adaptation_set(ty)?;
                let c = &mut self.c;
                let n = c.nb_as as usize;
                c.as_sets[n - 1].id = i as i32;
                c.streams[i].as_idx = c.nb_as;
                c.as_sets[n - 1].nb_streams += 1;
            }
            return self.check_adaptation_sets(s);
        };

        #[derive(PartialEq)]
        enum State {
            NewSet,
            ParseDefault,
            ParsingStreams,
            ParseSegDuration,
            ParseFragDuration,
        }
        let mut state = State::NewSet;
        let mut p = p.as_str();
        while !p.is_empty() {
            if p.starts_with(' ') {
                p = &p[1..];
                continue;
            }
            if state == State::NewSet {
                if let Some(n) = av_strstart(p, "id=") {
                    p = &p[n..];
                    let n = strcspn(p, ",");
                    let id_str = &p[..n];
                    let i = match c_strtol(id_str, 10) {
                        Some(v) => v,
                        None => return Err(AVERROR_EINVAL),
                    };
                    let nb_as = self.c.nb_as;
                    if i < 0 || i > nb_as {
                        return Err(AVERROR_EINVAL);
                    }
                    self.add_adaptation_set(AVMEDIA_TYPE_UNKNOWN)?;
                    {
                        let c = &mut self.c;
                        let n_as = c.nb_as as usize;
                        c.as_sets[n_as - 1].id = i;
                    }
                    p = &p[n..];
                    if !p.is_empty() {
                        p = &p[1..];
                    }
                    state = State::ParseDefault;
                    continue;
                }
            }
            if state != State::NewSet {
                if let Some(n) = av_strstart(p, "seg_duration=") {
                    p = &p[n..];
                    state = State::ParseSegDuration;
                    continue;
                }
                if let Some(n) = av_strstart(p, "frag_duration=") {
                    p = &p[n..];
                    state = State::ParseFragDuration;
                    continue;
                }
            }
            if state == State::ParseSegDuration || state == State::ParseFragDuration {
                let n = strcspn(p, ",");
                let str_ = &p[..n];
                p = &p[n..];
                if !p.is_empty() {
                    p = &p[1..];
                }
                let mut usecs: i64 = 0;
                let ret = av_parse_time(&mut usecs, str_, true);
                if ret < 0 {
                    return Err(ret);
                }
                let c = &mut self.c;
                let n_as = c.nb_as as usize;
                if state == State::ParseSegDuration {
                    c.as_sets[n_as - 1].seg_duration = usecs;
                } else {
                    c.as_sets[n_as - 1].frag_duration = usecs;
                }
                state = State::ParseDefault;
                continue;
            }
            if state != State::NewSet {
                if let Some(n) = av_strstart(p, "frag_type=") {
                    p = &p[n..];
                    let n = strcspn(p, ",");
                    let type_str = &p[..n];
                    p = &p[n..];
                    if !p.is_empty() {
                        p = &p[1..];
                    }
                    let c = &mut self.c;
                    let n_as = c.nb_as as usize;
                    if type_str == "duration" {
                        c.as_sets[n_as - 1].frag_type = FRAG_TYPE_DURATION;
                    } else if type_str == "pframes" {
                        c.as_sets[n_as - 1].frag_type = FRAG_TYPE_PFRAMES;
                    } else if type_str == "every_frame" {
                        c.as_sets[n_as - 1].frag_type = FRAG_TYPE_EVERY_FRAME;
                    } else if type_str == "none" {
                        c.as_sets[n_as - 1].frag_type = FRAG_TYPE_NONE;
                    } else {
                        // C: av_log(...) + `return ret;` where ret is 0 here
                        // (uninitialized in C unless a duration was parsed
                        // first); modelled as success with frag_type unchanged.
                        return Ok(());
                    }
                    state = State::ParseDefault;
                    continue;
                }
                if let Some(n) = av_strstart(p, "descriptor=") {
                    p = &p[n..];
                    // n = strcspn(p, ">") + 1; //followed by one comma, so plus 1
                    let n = strcspn(p, ">") + 1;
                    let nb_as = self.c.nb_as;
                    if n < p.len() {
                        let c = &mut self.c;
                        c.as_sets[(nb_as - 1) as usize].descriptor = Some(p[..n].to_string());
                    } else {
                        // Parse error, descriptor string should be a self-closing xml tag
                        return Err(AVERROR_EINVAL);
                    }
                    p = &p[n..];
                    if !p.is_empty() {
                        p = &p[1..];
                    }
                    state = State::ParseDefault;
                    continue;
                }
                if let Some(n) = av_strstart(p, "trick_id=") {
                    p = &p[n..];
                    let n = strcspn(p, ",");
                    let trick_id_str = &p[..n];
                    p = &p[n..];
                    let trick_idx = match c_strtol(trick_id_str, 10) {
                        Some(v) => v,
                        None => return Err(AVERROR_EINVAL),
                    };
                    if trick_idx < 0 {
                        return Err(AVERROR_EINVAL);
                    }
                    let c = &mut self.c;
                    let n_as = c.nb_as as usize;
                    c.as_sets[n_as - 1].trick_idx = trick_idx;
                    if !p.is_empty() {
                        p = &p[1..];
                    }
                    state = State::ParseDefault;
                    continue;
                }
                if let Some(n) = av_strstart(p, "streams=") {
                    p = &p[n..];
                    state = State::ParsingStreams;
                    continue;
                }
            }
            if state == State::ParsingStreams {
                let n = strcspn(p, " ,");
                let idx_str = &p[..n];
                p = &p[n..];
                let (nb_as, media_type) = {
                    let c = &self.c;
                    (c.nb_as, c.as_sets[(c.nb_as - 1) as usize].media_type)
                };
                // if value is "a" or "v", map all streams of that type
                if media_type == AVMEDIA_TYPE_UNKNOWN
                    && (idx_str.starts_with('v') || idx_str.starts_with('a'))
                {
                    let ty = if idx_str.starts_with('v') {
                        AVMEDIA_TYPE_VIDEO
                    } else {
                        AVMEDIA_TYPE_AUDIO
                    };
                    for i in 0..s.streams.len() {
                        if s.streams[i].codecpar.codec_type != ty {
                            continue;
                        }
                        let mt = s.streams[i].codecpar.codec_type;
                        self.c.as_sets[(nb_as - 1) as usize].media_type = mt;
                        self.adaptation_set_add_stream(s, nb_as, i as i32)?;
                    }
                } else {
                    // select single stream
                    let i = match c_strtol(idx_str, 10) {
                        Some(v) => v,
                        None => return Err(AVERROR_EINVAL),
                    };
                    if i < 0 || i as usize >= s.streams.len() {
                        return Err(AVERROR_EINVAL);
                    }
                    if media_type == AVMEDIA_TYPE_UNKNOWN {
                        let mt = s.streams[i as usize].codecpar.codec_type;
                        self.c.as_sets[(nb_as - 1) as usize].media_type = mt;
                    }
                    self.adaptation_set_add_stream(s, nb_as, i)?;
                }
                if p.starts_with(' ') {
                    state = State::NewSet;
                }
                if !p.is_empty() {
                    p = &p[1..];
                }
                continue;
            }
            return Err(AVERROR_EINVAL);
        }

        self.check_adaptation_sets(s)
    }

    /// The `end:` block of `parse_adaptation_sets`: unassigned-stream and
    /// trick-mode reference checks.
    fn check_adaptation_sets(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        let c = &self.c;
        for i in 0..s.streams.len() {
            if c.streams[i].as_idx == 0 {
                // Stream %d is not mapped to an AdaptationSet
                return Err(AVERROR_EINVAL);
            }
        }
        for i in 0..c.nb_as as usize {
            let trick_idx = c.as_sets[i].trick_idx;
            if trick_idx < 0 {
                continue;
            }
            let mut n = 0usize;
            while n < c.nb_as as usize {
                if c.as_sets[n].id == trick_idx {
                    break;
                }
                n += 1;
            }
            if n >= c.nb_as as usize {
                // reference AdaptationSet id not found for trick mode
                return Err(AVERROR_EINVAL);
            }
        }
        Ok(())
    }

    /// `add_adaptation_set` (dashenc.c).
    fn add_adaptation_set(&mut self, ty: i32) -> Result<(), i32> {
        let c = &mut self.c;
        if c.profile & MPD_PROFILE_DVB != 0 && c.nb_as + 1 > 16 {
            return Err(AVERROR_EINVAL);
        }
        c.as_sets.push(AdaptationSet {
            media_type: ty,
            frag_type: -1,
            trick_idx: -1,
            ..AdaptationSet::default()
        });
        c.nb_as += 1;
        Ok(())
    }

    /// `adaptation_set_add_stream` (dashenc.c).
    fn adaptation_set_add_stream(
        &mut self,
        s: &AVFormatContext,
        as_idx: i32,
        i: i32,
    ) -> Result<(), i32> {
        let c = &mut self.c;
        let as_set = &mut c.as_sets[(as_idx - 1) as usize];
        let os = &mut c.streams[i as usize];
        if as_set.media_type != s.streams[i as usize].codecpar.codec_type {
            // Codec type of stream doesn't match AdaptationSet's media type
            return Err(AVERROR_EINVAL);
        } else if os.as_idx != 0 {
            // Stream is already assigned to an AdaptationSet
            return Err(AVERROR_EINVAL);
        }
        if c.profile & MPD_PROFILE_DVB != 0 && as_set.nb_streams + 1 > 16 {
            return Err(AVERROR_EINVAL);
        }
        os.as_idx = as_idx;
        as_set.nb_streams += 1;
        Ok(())
    }

    /// `dash_write_header` (the C `.write_header`).
    fn dash_write_header(&mut self, s: &mut AVFormatContext) -> Result<(), i32> {
        for i in 0..s.streams.len() {
            // avformat_write_header(os->ctx, NULL)
            self.c.streams[i].ctx.as_mut().unwrap().muxer.write_header()?;
            // Only for WebM segment, since for mp4 delay_moov is set and
            // the init segment is thus flushed after the first packets.
            if self.c.streams[i].segment_type == SEGMENT_TYPE_WEBM {
                self.flush_init_segment(i)?;
            }
        }
        Ok(())
    }

    /// `flush_init_segment` (dashenc.c).
    fn flush_init_segment(&mut self, i: usize) -> Result<(), i32> {
        let single_file = self.c.single_file != 0;
        let dirname = self.c.dirname.clone();
        let os = &mut self.c.streams[i];
        let range_length = flush_dynbuf(os, single_file)?;
        os.pos = range_length as i64;
        os.init_range_length = range_length;
        if !single_file {
            // dashenc_io_close(s, &os->out, filename)
            let filename = format!("{dirname}{}", os.initfile);
            let _ = filename;
            if let Some(mut out) = os.out.take() {
                let _ = out.avio_flush();
                drop(out);
            }
        }
        Ok(())
    }
}

impl DashMuxer {
    /// `dash_write_packet` (the C `.write_packet`). The C holds
    /// `OutputStream *os` / `AdaptationSet *as` across the whole function;
    /// Rust scopes those borrows into blocks because `dash_flush` /
    /// `dash_parse_prft` / `flush_init_segment` need `&mut self`.
    fn dash_write_packet(&mut self, s: &mut AVFormatContext, pkt_in: &AVPacket) -> Result<(), i32> {
        let mut pkt = pkt_in.clone();
        let si = pkt.stream_index as usize;
        let as_idx = {
            let c = &self.c;
            (c.streams[si].as_idx - 1) as usize
        };
        let st_time_base = s.streams[si].time_base;
        let st_codec_type = s.streams[si].codecpar.codec_type;
        let st_video_delay = s.streams[si].codecpar.video_delay;
        let st_avg_frame_rate = s.streams[si].avg_frame_rate;

        // update_stream_extradata + heuristic duration guess + last_dts
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            update_stream_extradata(os, &pkt, &st_avg_frame_rate)?;
            // Fill in a heuristic guess of the packet duration, if none is
            // available. The mp4 muxer will do something similar (for the last
            // packet in a fragment) if nothing is set; by setting a nonzero
            // duration here we know the exact timestamps of fragments.
            if pkt.duration == 0 && os.last_dts != AV_NOPTS_VALUE {
                pkt.duration = pkt.dts - os.last_dts;
            }
            os.last_dts = pkt.dts;
        }

        // If forcing the stream to start at 0, the mp4 muxer will set the
        // start timestamps to 0. Do the same here, to avoid mismatches.
        {
            let avoid = self.avoid_negative_ts;
            let c = &mut self.c;
            let os = &mut c.streams[si];
            if os.first_pts == AV_NOPTS_VALUE && avoid == AVFMT_AVOID_NEG_TS_MAKE_ZERO {
                pkt.pts -= pkt.dts;
                pkt.dts = 0;
            }
        }

        if self.c.write_prft != 0 {
            dash_parse_prft(&mut self.c, &mut pkt)?;
        }

        // first_pts / last_pts / availability_start_time
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            if os.first_pts == AV_NOPTS_VALUE {
                os.first_pts = pkt.pts;
            }
            os.last_pts = pkt.pts;
            if c.availability_start_time.is_empty() {
                let start_time_us = av_gettime();
                let mpd_start_time_us = if c.availability_start_time_ms != 0 {
                    c.availability_start_time_ms.wrapping_mul(1000)
                } else {
                    start_time_us
                };
                c.start_time_s = start_time_us / 1_000_000;
                c.availability_start_time = format_date(mpd_start_time_us);
            }
        }

        // availability_time_offset
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            let as_set = &mut c.as_sets[as_idx];
            if os.packets_written == 0 {
                os.availability_time_offset = 0.0;
            }
            if os.availability_time_offset == 0.0
                && ((os.frag_type == FRAG_TYPE_DURATION && os.seg_duration != os.frag_duration)
                    || (os.frag_type == FRAG_TYPE_EVERY_FRAME && pkt.duration != 0))
            {
                let frame_duration: i64 = match os.frag_type {
                    FRAG_TYPE_DURATION => os.frag_duration,
                    FRAG_TYPE_EVERY_FRAME => {
                        av_rescale_q(pkt.duration, st_time_base, AV_TIME_BASE_Q)
                    }
                    _ => 0,
                };
                os.availability_time_offset = (os.seg_duration as f64
                    - frame_duration as f64)
                    / AV_TIME_BASE as f64;
                as_set.max_frag_duration = frame_duration.max(as_set.max_frag_duration);
            }
        }

        let (elapsed_duration, seg_end_duration) = {
            let c = &self.c;
            let os = &c.streams[si];
            if c.use_template != 0 && c.use_timeline == 0 {
                (
                    pkt.pts - os.first_pts,
                    i64::from(os.segment_index) * os.seg_duration,
                )
            } else {
                (pkt.pts - os.start_pts, os.seg_duration)
            }
        };

        // Parse the packets only in scenarios where it's needed
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            let as_set = &c.as_sets[as_idx];
            if os.parser.is_some() && (os.frag_type == FRAG_TYPE_PFRAMES || as_set.trick_idx >= 0) {
                let pict_type = {
                    let parser = os.parser.as_mut().unwrap();
                    let avctx = os.parser_avctx.as_mut().unwrap();
                    let _ = av_parser_parse2(parser, avctx, pkt.data(), pkt.pts, pkt.dts, pkt.pos);
                    parser.pict_type
                };
                os.coding_dependency |= i32::from(pict_type != picture_type::I);
            }
        }

        let do_flush = {
            let c = &self.c;
            let os = &c.streams[si];
            pkt.flags & pkt_flag::KEY != 0
                && os.packets_written != 0
                && av_compare_ts(elapsed_duration, st_time_base, seg_end_duration, AV_TIME_BASE_Q)
                    >= 0
        };
        if do_flush {
            {
                let c = &mut self.c;
                let os = &mut c.streams[si];
                if c.has_video == 0 || st_codec_type == AVMEDIA_TYPE_VIDEO {
                    c.last_duration =
                        av_rescale_q(pkt.pts - os.start_pts, st_time_base, AV_TIME_BASE_Q);
                    c.total_duration =
                        av_rescale_q(pkt.pts - os.first_pts, st_time_base, AV_TIME_BASE_Q);

                    if (c.use_timeline == 0 || c.use_template == 0) && os.last_duration != 0 {
                        if c.last_duration < os.last_duration * 9 / 10
                            || c.last_duration > os.last_duration * 11 / 10
                        {
                            // Segment durations differ too much, enable
                            // use_timeline and use_template, or keep a stricter
                            // keyframe interval
                        }
                    }
                }

                if c.write_prft != 0
                    && os.producer_reference_time.wallclock != 0
                    && os.producer_reference_time_str.is_empty()
                {
                    os.producer_reference_time_str =
                        format_date(os.producer_reference_time.wallclock);
                }
            }
            // dash_flush(s, 0, pkt->stream_index)
            self.dash_flush(s, 0, pkt.stream_index)?;
        }

        // start_pts / max_pts
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            if os.packets_written == 0 {
                // If we wrote a previous segment, adjust the start time of the
                // segment to the end of the previous one (which is the same as
                // the mp4 muxer does). This avoids gaps in the timeline.
                if os.max_pts != AV_NOPTS_VALUE {
                    os.start_pts = os.max_pts;
                } else {
                    os.start_pts = pkt.pts;
                }
            }
            if os.max_pts == AV_NOPTS_VALUE {
                os.max_pts = pkt.pts + pkt.duration;
            } else {
                os.max_pts = os.max_pts.max(pkt.pts + pkt.duration);
            }
        }

        // P-frame reordering fragment flush
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            let as_set = &mut c.as_sets[as_idx];
            if st_codec_type == AVMEDIA_TYPE_VIDEO
                && os.frag_type == FRAG_TYPE_PFRAMES
                && os.packets_written != 0
            {
                // av_assert0(os->parser)
                let pict_type = os.parser.as_ref().map_or(0, |p| p.pict_type);
                if (pict_type == picture_type::P && st_video_delay != 0
                    && os.last_flags & pkt_flag::KEY == 0)
                    || pkt.flags & pkt_flag::KEY != 0
                {
                    // av_write_frame(os->ctx, NULL)
                    os.ctx.as_mut().unwrap().muxer.write_frame(None)?;
                    if os.availability_time_offset == 0.0 {
                        let frag_duration =
                            av_rescale_q(os.total_pkt_duration, st_time_base, AV_TIME_BASE_Q);
                        os.availability_time_offset = (os.seg_duration as f64
                            - frag_duration as f64)
                            / AV_TIME_BASE as f64;
                        as_set.max_frag_duration =
                            frag_duration.max(as_set.max_frag_duration);
                    }
                }
            }
        }

        // gop_size
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            let trick_idx = c.as_sets[as_idx].trick_idx;
            if pkt.flags & pkt_flag::KEY != 0
                && (os.packets_written != 0 || os.nb_segments != 0)
                && os.gop_size == 0
                && trick_idx < 0
            {
                os.gop_size = os.last_duration
                    + av_rescale_q(os.total_pkt_duration, st_time_base, AV_TIME_BASE_Q);
                c.max_gop_size = c.max_gop_size.max(os.gop_size);
            }
        }

        // ff_write_chained(os->ctx, 0, pkt, s, 0) + counters
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            os.ctx.as_mut().unwrap().muxer.write_frame(Some(&pkt))?;
            os.packets_written += 1;
            os.total_pkt_size += pkt.size() as i32;
            os.total_pkt_duration += pkt.duration;
            os.last_flags = pkt.flags;
        }

        // if (!os->init_range_length) flush_init_segment(s, os);
        let init_range_length = self.c.streams[si].init_range_length;
        if init_range_length == 0 {
            self.flush_init_segment(si)?;
        }

        // open the output context when the first frame of a segment is ready
        let mut opened_segment = false;
        {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            let single_file = c.single_file;
            if single_file == 0 && os.packets_written == 1 {
                let use_rename = dash_find_protocol_name(&s.url) == Some("file");
                if os.segment_type == SEGMENT_TYPE_MP4 {
                    write_styp(os.ctx.as_mut().unwrap().muxer.as_mut())?;
                }
                os.filename.clear();
                os.full_path.clear();
                os.temp_path.clear();
                let media_seg_name = os.media_seg_name.clone().unwrap_or_default();
                os.filename = fill_tmpl_params(
                    &media_seg_name,
                    pkt.stream_index,
                    os.segment_index,
                    os.bit_rate,
                    os.start_pts,
                );
                os.full_path = format!("{}{}", c.dirname, os.filename);
                os.temp_path = if use_rename {
                    format!("{}.tmp", os.full_path)
                } else {
                    os.full_path.clone()
                };
                let mut opts: Option<AVDictionary> = None;
                set_http_options_fields(
                    &mut opts,
                    c.method.as_deref(),
                    c.http_opts.as_ref(),
                    c.user_agent.as_deref(),
                    c.http_persistent,
                    c.timeout,
                );
                let ignore_io_errors = c.ignore_io_errors;
                let temp_path = os.temp_path.clone();
                let pb = self
                    .io
                    .io_open_write(&temp_path, opts.as_ref())
                    .map_err(|e| handle_io_open_error(ignore_io_errors, e, &temp_path))?;
                os.out = Some(pb);
                opened_segment = true;
            }
        }
        if opened_segment {
            let streaming = self.c.streaming;
            let lhls = self.c.lhls;
            // in streaming mode, the segments are available for playing before
            // fully written but the manifest is needed so that clients can
            // discover the segment filenames.
            if streaming != 0 {
                write_manifest(&mut self.c, s, &mut *self.io, 0)?;
            }
            if lhls != 0 {
                let use_rename = dash_find_protocol_name(&s.url) == Some("file");
                let prefetch_url = if use_rename {
                    None
                } else {
                    Some(self.c.streams[si].filename.clone())
                };
                let representation_id = pkt.stream_index;
                let dirname = self.c.dirname.clone();
                let hls_playlist = self.c.hls_playlist;
                let window_size = self.c.window_size;
                let start_time_s = self.c.start_time_s;
                let single_file = self.c.single_file;
                write_hls_media_playlist(
                    &mut self.c.streams[si],
                    s,
                    &mut *self.io,
                    hls_playlist,
                    window_size,
                    start_time_s,
                    single_file,
                    &dirname,
                    representation_id,
                    0,
                    prefetch_url.as_deref(),
                );
            }
        }

        // write out the data immediately in streaming mode
        if self.c.streaming != 0 && self.c.streams[si].segment_type == SEGMENT_TYPE_MP4 {
            let c = &mut self.c;
            let os = &mut c.streams[si];
            let ctx = os.ctx.as_mut().unwrap();
            ctx.muxer.flush();
            let len = ctx.muxer.dyn_buf().len() as i32;
            if os.out.is_some() {
                let written_len = os.written_len.max(0) as usize;
                let buf = ctx.muxer.dyn_buf().to_vec();
                if written_len <= buf.len() {
                    let _ = os.out.as_mut().unwrap().avio_write(&buf[written_len..]);
                }
                let _ = os.out.as_mut().unwrap().avio_flush();
            }
            os.written_len = len;
        }

        Ok(())
    }

    /// `dash_write_trailer` (the C `.write_trailer`).
    fn dash_write_trailer(&mut self, s: &mut AVFormatContext) -> Result<(), i32> {
        {
            let c = &mut self.c;
            if !s.streams.is_empty() {
                let os = &c.streams[0];
                // If no segments have been written so far, try to do a crude
                // guess of the segment duration
                if c.last_duration == 0 {
                    c.last_duration = av_rescale_q(
                        os.max_pts - os.start_pts,
                        s.streams[0].time_base,
                        AV_TIME_BASE_Q,
                    );
                }
                c.total_duration = av_rescale_q(
                    os.max_pts - os.first_pts,
                    s.streams[0].time_base,
                    AV_TIME_BASE_Q,
                );
            }
        }
        self.dash_flush(s, 1, -1)?;

        if self.c.remove_at_exit != 0 {
            for i in 0..s.streams.len() {
                let (nb_segments, initfile, segment_type) = {
                    let os = &self.c.streams[i];
                    (os.nb_segments, os.initfile.clone(), os.segment_type)
                };
                let dirname = self.c.dirname.clone();
                let hls_playlist = self.c.hls_playlist;
                let master_playlist_created = self.c.master_playlist_created;
                let hls_master_name = self.c.hls_master_name.clone().unwrap_or_default();
                {
                    let c = &mut self.c;
                    let io = &mut *self.io;
                    dashenc_delete_media_segments(c, io, i, nb_segments);
                    dashenc_delete_segment_file(c, io, &initfile);
                    if hls_playlist != 0 && segment_type == SEGMENT_TYPE_MP4 {
                        let filename = get_hls_playlist_name(Some(&dirname), i as i32);
                        dashenc_delete_file(c, io, &filename);
                    }
                }
                let url = s.url.clone();
                {
                    let c = &self.c;
                    let io = &mut *self.io;
                    dashenc_delete_file(c, io, &url);
                }
                if hls_playlist != 0 && master_playlist_created != 0 {
                    let filename = format!("{dirname}{hls_master_name}");
                    let c = &self.c;
                    let io = &mut *self.io;
                    dashenc_delete_file(c, io, &filename);
                }
            }
        }

        Ok(())
    }

    /// `dash_flush` (dashenc.c).
    fn dash_flush(&mut self, s: &mut AVFormatContext, final_: i32, stream: i32) -> Result<(), i32> {
        let c = &mut self.c;
        let io = &mut *self.io;
        let use_rename = dash_find_protocol_name(&s.url) == Some("file");

        let mut cur_flush_segment_index = 0;
        let mut next_exp_index = -1;
        if stream >= 0 {
            let su = stream as usize;
            cur_flush_segment_index = c.streams[su].segment_index;
            // finding the next segment's expected index, based on the current
            // pts value
            if c.use_template != 0
                && c.use_timeline == 0
                && c.index_correction != 0
                && c.streams[su].last_pts != AV_NOPTS_VALUE
                && c.streams[su].first_pts != AV_NOPTS_VALUE
            {
                let pts_diff = av_rescale_q(
                    c.streams[su].last_pts - c.streams[su].first_pts,
                    s.streams[su].time_base,
                    AV_TIME_BASE_Q,
                );
                next_exp_index = ((pts_diff / c.streams[su].seg_duration) + 1) as i32;
            }
        }

        let mut ret: i32 = 0;
        for i in 0..s.streams.len() {
            let range_length;
            let mut index_length = 0;
            if c.streams[i].packets_written == 0 {
                continue;
            }
            // Flush the single stream that got a keyframe right now.
            // Flush all audio streams as well, in sync with video keyframes,
            // but not the other video streams.
            if stream >= 0 && i != stream as usize {
                let stream_type = s.streams[stream as usize].codecpar.codec_type;
                let i_type = s.streams[i].codecpar.codec_type;
                if stream_type != AVMEDIA_TYPE_VIDEO && i_type != AVMEDIA_TYPE_VIDEO {
                    continue;
                }
                if i_type != AVMEDIA_TYPE_AUDIO {
                    continue;
                }
                // Make sure we don't flush audio streams multiple times, when
                // all video streams are flushed one at a time.
                if c.has_video != 0 && c.streams[i].segment_index > cur_flush_segment_index {
                    continue;
                }
            }

            let single_file = c.single_file != 0;
            if single_file {
                let dirname = c.dirname.clone();
                let initfile = c.streams[i].initfile.clone();
                c.streams[i].full_path = format!("{dirname}{initfile}");
            }

            let st_time_base = s.streams[i].time_base;
            let os = &mut c.streams[i];
            match flush_dynbuf(os, single_file) {
                Ok(rl) => range_length = rl,
                Err(e) => {
                    ret = e;
                    break;
                }
            }
            os.packets_written = 0;

            if single_file {
                let full_path = os.full_path.clone();
                let pos = os.pos;
                index_length = find_index_range(io, &full_path, pos);
            } else {
                // dashenc_io_close(s, &os->out, os->temp_path)
                if let Some(mut out) = os.out.take() {
                    let _ = out.avio_flush();
                    drop(out);
                }
                if use_rename {
                    let temp_path = os.temp_path.clone();
                    let full_path = os.full_path.clone();
                    ret = io.rename(&temp_path, &full_path);
                    if ret < 0 {
                        break;
                    }
                }
            }

            let duration = av_rescale_q(os.max_pts - os.start_pts, st_time_base, AV_TIME_BASE_Q);
            os.last_duration = os.last_duration.max(duration);

            if os.muxer_overhead == 0 && os.max_pts > os.start_pts {
                os.muxer_overhead = ((range_length as i64 - i64::from(os.total_pkt_size))
                    .wrapping_mul(8)
                    .wrapping_mul(AV_TIME_BASE)
                    / duration) as i32;
            }
            os.total_pkt_size = 0;
            os.total_pkt_duration = 0;

            if os.bit_rate == 0 && os.first_segment_bit_rate == 0 {
                os.first_segment_bit_rate =
                    ((range_length as i64) * 8 * AV_TIME_BASE / duration) as i32;
            }
            let filename = os.filename.clone();
            let start_pts = os.start_pts;
            let max_pts = os.max_pts;
            let pos = os.pos;
            add_segment(
                os,
                &filename,
                start_pts,
                max_pts - start_pts,
                pos,
                range_length,
                index_length,
                next_exp_index,
            );
            os.pos += range_length as i64;
        }

        if c.window_size != 0 {
            for i in 0..s.streams.len() {
                let remove_count = c.streams[i].nb_segments - c.window_size - c.extra_window_size;
                if remove_count > 0 {
                    dashenc_delete_media_segments(c, io, i, remove_count);
                }
            }
        }

        if final_ != 0 {
            for i in 0..s.streams.len() {
                let ctx_inited = c.streams[i].ctx_inited;
                if ctx_inited {
                    let file_size = c.streams[i].ctx.as_ref().unwrap().muxer.tell();
                    c.streams[i].ctx.as_mut().unwrap().muxer.write_trailer()?;
                    if c.global_sidx != 0 {
                        let sidx_size = c.streams[i].ctx.as_ref().unwrap().muxer.tell() - file_size;
                        let (start_index, _start_number) =
                            get_start_index_number(&c.streams[i], c.window_size);
                        if start_index >= c.streams[i].nb_segments
                            || c.streams[i].segment_type != SEGMENT_TYPE_MP4
                        {
                            continue;
                        }
                        c.streams[i].init_range_length += sidx_size as i32;
                        for j in start_index as usize..c.streams[i].nb_segments as usize {
                            c.streams[i].segments[j].start_pos += sidx_size;
                        }
                    }
                }
            }
        }
        if ret >= 0 {
            if c.has_video != 0 && final_ == 0 {
                c.nr_of_streams_flushed += 1;
                if c.nr_of_streams_flushed != c.nr_of_streams_to_flush {
                    return Ok(());
                }
                c.nr_of_streams_flushed = 0;
            }
            // In streaming mode the manifest is written at the beginning
            // of the segment instead
            if c.streaming == 0 || final_ != 0 {
                write_manifest(c, s, io, final_)?;
            }
        }
        Ok(())
    }

    /// `dash_free` (the C `.deinit`): release every owned resource.
    fn dash_free(&mut self) {
        let c = &mut self.c;
        c.as_sets.clear();
        c.nb_as = 0;
        for os in &mut c.streams {
            if let Some(ctx) = os.ctx.as_mut() {
                if c.single_file != 0 {
                    // ff_format_io_close(s, &os->ctx->pb)
                    let _ = ctx.muxer.close_pb();
                } else {
                    // ffio_free_dyn_buf(&os->ctx->pb)
                    ctx.muxer.open_dyn_buf().ok();
                }
            }
            // ff_format_io_close(s, &os->out)
            if let Some(mut out) = os.out.take() {
                let _ = out.avio_flush();
                drop(out);
            }
            // avcodec_free_context(&os->parser_avctx)
            avcodec_free_context(&mut os.parser_avctx);
            // av_parser_close(os->parser)
            av_parser_close(&mut os.parser);
            os.segments.clear();
            os.single_file_name = None;
            os.init_seg_name = None;
            os.media_seg_name = None;
        }
        c.streams.clear();
        // ff_format_io_close(s, &c->mpd_out / m3u8_out / http_delete)
        if let Some(mut mpd) = c.mpd_out.take() {
            let _ = mpd.avio_flush();
            drop(mpd);
        }
        if let Some(mut m3u8) = c.m3u8_out.take() {
            let _ = m3u8.avio_flush();
            drop(m3u8);
        }
        if let Some(mut del) = c.http_delete.take() {
            let _ = del.avio_flush();
            drop(del);
        }
    }
}

/// `strlcat` into a `String` capped at `size` bytes (the C fixed buffers).
fn strlcat_buf(buf: &mut String, src: &str, size: usize) {
    if size == 0 {
        return;
    }
    let cur = buf.len().min(size - 1);
    let room = size - 1 - cur;
    let take = src.len().min(room);
    buf.truncate(cur);
    buf.push_str(&src[..take]);
}

/// `write_manifest` (dashenc.c).
fn write_manifest(
    c: &mut DASHContext,
    s: &mut AVFormatContext,
    io: &mut dyn DashIo,
    final_: i32,
) -> Result<(), i32> {
    let use_rename = dash_find_protocol_name(&s.url) == Some("file");
    let temp_filename = if use_rename {
        format!("{}.tmp", s.url)
    } else {
        s.url.clone()
    };

    let mut opts: Option<AVDictionary> = None;
    set_http_options(&mut opts, c);
    let mpd = io
        .io_open_write(&temp_filename, opts.as_ref())
        .map_err(|e| handle_io_open_error(c.ignore_io_errors, e, &temp_filename))?;
    c.mpd_out = Some(mpd);
    let mut out = c.mpd_out.take().unwrap();

    let _ = avio_printf(&mut *out, format_args!("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"));
    let _ = avio_printf(
        &mut *out,
        format_args!(
            "<MPD xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"\n\txmlns=\"urn:mpeg:dash:schema:mpd:2011\"\n\txmlns:xlink=\"http://www.w3.org/1999/xlink\"\n\txsi:schemaLocation=\"urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd\"\n\tprofiles=\""
        ),
    );
    if c.profile & MPD_PROFILE_DASH != 0 {
        let _ = avio_printf(
            &mut *out,
            format_args!(
                "{}{}",
                "urn:mpeg:dash:profile:isoff-live:2011",
                if c.profile & MPD_PROFILE_DVB != 0 { "," } else { "\"\n" }
            ),
        );
    }
    if c.profile & MPD_PROFILE_DVB != 0 {
        let _ = avio_printf(
            &mut *out,
            format_args!("{}", "urn:dvb:dash:profile:dvb-dash:2014\"\n"),
        );
    }
    let _ = avio_printf(
        &mut *out,
        format_args!(
            "\ttype=\"{}\"\n",
            if final_ != 0 { "static" } else { "dynamic" }
        ),
    );
    if final_ != 0 {
        let _ = avio_printf(&mut *out, format_args!("\tmediaPresentationDuration=\""));
        write_time(&mut *out, c.total_duration);
        let _ = avio_printf(&mut *out, format_args!("\"\n"));
    } else {
        let mut update_period = c.last_duration / AV_TIME_BASE;
        if c.use_template != 0 && c.use_timeline == 0 {
            update_period = 500;
        }
        if c.update_period != 0 {
            update_period = c.update_period;
        }
        let _ = avio_printf(
            &mut *out,
            format_args!("\tminimumUpdatePeriod=\"PT{}S\"\n", update_period),
        );
        if c.ldash == 0 {
            if c.suggested_presentation_delay != 0 {
                let _ = avio_printf(&mut *out, format_args!("\tsuggestedPresentationDelay=\""));
                write_time(&mut *out, c.suggested_presentation_delay);
                let _ = avio_printf(&mut *out, format_args!("\"\n"));
            } else {
                let _ = avio_printf(
                    &mut *out,
                    format_args!(
                        "\tsuggestedPresentationDelay=\"PT{}S\"\n",
                        c.last_duration / AV_TIME_BASE
                    ),
                );
            }
        }
        if !c.availability_start_time.is_empty() {
            let _ = avio_printf(
                &mut *out,
                format_args!(
                    "\tavailabilityStartTime=\"{}\"\n",
                    c.availability_start_time
                ),
            );
        }
        let now_str = format_date(av_gettime());
        if !now_str.is_empty() {
            let _ = avio_printf(&mut *out, format_args!("\tpublishTime=\"{}\"\n", now_str));
        }
        if c.window_size != 0 && c.use_template != 0 {
            let _ = avio_printf(&mut *out, format_args!("\ttimeShiftBufferDepth=\""));
            write_time(&mut *out, c.last_duration.wrapping_mul(i64::from(c.window_size)));
            let _ = avio_printf(&mut *out, format_args!("\"\n"));
        }
    }
    let _ = avio_printf(&mut *out, format_args!("\tmaxSegmentDuration=\""));
    write_time(&mut *out, c.max_segment_duration);
    let _ = avio_printf(&mut *out, format_args!("\"\n"));
    let _ = avio_printf(&mut *out, format_args!("\tminBufferTime=\""));
    write_time(
        &mut *out,
        if c.ldash != 0 && c.max_gop_size != 0 {
            c.max_gop_size
        } else {
            c.last_duration * 2
        },
    );
    let _ = avio_printf(&mut *out, format_args!("\">\n"));
    let _ = avio_printf(&mut *out, format_args!("\t<ProgramInformation>\n"));
    let title = av_dict_get(s.metadata.as_ref(), "title", None, 0)
        .and_then(|e| e.value.clone());
    if let Some(title) = title {
        let escaped = xmlescape(&title);
        let _ = avio_printf(
            &mut *out,
            format_args!("\t\t<Title>{}</Title>\n", escaped),
        );
    }
    let _ = avio_printf(&mut *out, format_args!("\t</ProgramInformation>\n"));

    let _ = avio_printf(&mut *out, format_args!("\t<ServiceDescription id=\"0\">\n"));
    if final_ == 0 && c.target_latency != 0 && c.target_latency_refid >= 0 {
        let _ = avio_printf(
            &mut *out,
            format_args!(
                "\t\t<Latency target=\"{}\"",
                c.target_latency / 1000
            ),
        );
        if s.streams.len() > 1 {
            let _ = avio_printf(
                &mut *out,
                format_args!(" referenceId=\"{}\"", c.target_latency_refid),
            );
        }
        let _ = avio_printf(&mut *out, format_args!("/>\n"));
    }
    if av_cmp_q(c.min_playback_rate, AVRational::new(1, 1)) != 0
        || av_cmp_q(c.max_playback_rate, AVRational::new(1, 1)) != 0
    {
        let _ = avio_printf(
            &mut *out,
            format_args!(
                "\t\t<PlaybackRate min=\"{:.2}\" max=\"{:.2}\"/>\n",
                c.min_playback_rate.q2d(),
                c.max_playback_rate.q2d()
            ),
        );
    }
    let _ = avio_printf(&mut *out, format_args!("\t</ServiceDescription>\n"));

    if c.window_size != 0
        && !s.streams.is_empty()
        && c.streams[0].nb_segments > 0
        && c.use_template == 0
    {
        let os = &c.streams[0];
        let start_index = (os.nb_segments - c.window_size).max(0) as usize;
        let start_time = av_rescale_q(
            os.segments[start_index].time,
            s.streams[0].time_base,
            AV_TIME_BASE_Q,
        );
        let _ = avio_printf(&mut *out, format_args!("\t<Period id=\"0\" start=\""));
        write_time(&mut *out, start_time);
        let _ = avio_printf(&mut *out, format_args!("\">\n"));
    } else {
        let _ = avio_printf(&mut *out, format_args!("\t<Period id=\"0\" start=\"PT0.0S\">\n"));
    }

    for i in 0..c.nb_as as usize {
        write_adaptation_set(c, s, io, &mut *out, i as i32, final_)?;
    }
    let _ = avio_printf(&mut *out, format_args!("\t</Period>\n"));

    if let Some(utc_timing_url) = &c.utc_timing_url {
        let _ = avio_printf(
            &mut *out,
            format_args!(
                "\t<UTCTiming schemeIdUri=\"urn:mpeg:dash:utc:http-xsdate:2014\" value=\"{}\"/>\n",
                utc_timing_url
            ),
        );
    }

    let _ = avio_printf(&mut *out, format_args!("</MPD>\n"));
    let _ = out.avio_flush();
    drop(out);

    if use_rename {
        let ret = io.rename(&temp_filename, &s.url);
        if ret < 0 {
            return Err(ret);
        }
    }

    if c.hls_playlist != 0 {
        let master_playlist_created = c.master_playlist_created;
        let master_publish_rate = c.master_publish_rate;
        let segment_index = c.streams[0].segment_index;
        // Publish master playlist only the configured rate
        if master_playlist_created != 0
            && (master_publish_rate == 0 || segment_index % master_publish_rate != 0)
        {
            return Ok(());
        }

        let filename_hls = if !c.dirname.is_empty() {
            format!(
                "{}{}",
                c.dirname,
                c.hls_master_name.clone().unwrap_or_default()
            )
        } else {
            c.hls_master_name.clone().unwrap_or_default()
        };
        let temp_filename = if use_rename {
            format!("{}.tmp", filename_hls)
        } else {
            filename_hls.clone()
        };

        let mut opts: Option<AVDictionary> = None;
        set_http_options(&mut opts, c);
        let m3u8 = io
            .io_open_write(&temp_filename, opts.as_ref())
            .map_err(|e| handle_io_open_error(c.ignore_io_errors, e, &temp_filename))?;
        c.m3u8_out = Some(m3u8);
        let mut mout = c.m3u8_out.take().unwrap();

        ff_hls_write_playlist_version(&mut *mout, 7);

        if c.has_video != 0 {
            // treat audio streams as alternative renditions for video streams
            let audio_group = "A1";
            let mut audio_codec_str = String::new();
            let mut is_default = 1;
            let mut max_audio_bitrate = 0;

            for i in 0..s.streams.len() {
                let st = &s.streams[i];
                let os = &c.streams[i];
                if st.codecpar.codec_type != AVMEDIA_TYPE_AUDIO {
                    continue;
                }
                if os.segment_type != SEGMENT_TYPE_MP4 {
                    continue;
                }
                let playlist_file = get_hls_playlist_name(None, i as i32);
                ff_hls_write_audio_rendition(
                    &mut *mout,
                    Some(audio_group),
                    Some(&playlist_file),
                    None,
                    i as i32,
                    is_default,
                    st.codecpar.ch_layout.nb_channels,
                );
                max_audio_bitrate =
                    max_audio_bitrate.max(st.codecpar.bit_rate as i32 + os.muxer_overhead);
                if av_strnstr(&audio_codec_str, &os.codec_str, 128).is_none() {
                    if !audio_codec_str.is_empty() {
                        strlcat_buf(&mut audio_codec_str, ",", 128);
                    }
                    strlcat_buf(&mut audio_codec_str, &os.codec_str, 128);
                }
                is_default = 0;
            }

            for i in 0..s.streams.len() {
                let st = &s.streams[i];
                let os = &c.streams[i];
                let mut agroup: Option<&str> = None;
                let mut stream_bitrate = os.muxer_overhead;
                if os.bit_rate > 0 {
                    stream_bitrate += os.bit_rate;
                } else if final_ != 0 {
                    stream_bitrate += (os.pos * 8 * AV_TIME_BASE / c.total_duration) as i32;
                } else if os.first_segment_bit_rate > 0 {
                    stream_bitrate += os.first_segment_bit_rate;
                }
                if st.codecpar.codec_type != AVMEDIA_TYPE_VIDEO {
                    continue;
                }
                if os.segment_type != SEGMENT_TYPE_MP4 {
                    continue;
                }
                let mut codec_str = os.codec_str.clone();
                if max_audio_bitrate != 0 {
                    agroup = Some(audio_group);
                    stream_bitrate += max_audio_bitrate;
                    strlcat_buf(&mut codec_str, ",", 128);
                    strlcat_buf(&mut codec_str, &audio_codec_str, 128);
                }
                let playlist_file = get_hls_playlist_name(None, i as i32);
                ff_hls_write_stream_info(
                    Some(st),
                    &mut *mout,
                    stream_bitrate,
                    0,
                    Some(&playlist_file),
                    agroup,
                    Some(&codec_str),
                    None,
                    None,
                );
            }
        } else {
            // treat audio streams as separate renditions
            for i in 0..s.streams.len() {
                let st = &s.streams[i];
                let os = &c.streams[i];
                let mut stream_bitrate = os.muxer_overhead;
                if os.bit_rate > 0 {
                    stream_bitrate += os.bit_rate;
                } else if final_ != 0 {
                    stream_bitrate += (os.pos * 8 * AV_TIME_BASE / c.total_duration) as i32;
                } else if os.first_segment_bit_rate > 0 {
                    stream_bitrate += os.first_segment_bit_rate;
                }
                if st.codecpar.codec_type != AVMEDIA_TYPE_AUDIO {
                    continue;
                }
                if os.segment_type != SEGMENT_TYPE_MP4 {
                    continue;
                }
                let codec_str = os.codec_str.clone();
                let playlist_file = get_hls_playlist_name(None, i as i32);
                ff_hls_write_stream_info(
                    Some(st),
                    &mut *mout,
                    stream_bitrate,
                    0,
                    Some(&playlist_file),
                    None,
                    Some(&codec_str),
                    None,
                    None,
                );
            }
        }

        let _ = mout.avio_flush();
        drop(mout);
        if use_rename {
            let ret = io.rename(&temp_filename, &filename_hls);
            if ret < 0 {
                return Err(ret);
            }
        }
        c.master_playlist_created = 1;
    }

    Ok(())
}

/// `write_adaptation_set` (dashenc.c).
fn write_adaptation_set(
    c: &mut DASHContext,
    s: &AVFormatContext,
    io: &mut dyn DashIo,
    out: &mut dyn AvioWrite,
    as_index: i32,
    final_: i32,
) -> Result<(), i32> {
    // C: AdaptationSet *as = &c->as[as_index];  (cloned: the C pointer is
    // held across calls that in Rust would alias &mut DASHContext).
    let as_set = c.as_sets[as_index as usize].clone();
    let _ = avio_printf(
        out,
        format_args!(
            "\t\t<AdaptationSet id=\"{}\" contentType=\"{}\" startWithSAP=\"1\" segmentAlignment=\"true\" bitstreamSwitching=\"true\"",
            as_set.id,
            if as_set.media_type == AVMEDIA_TYPE_VIDEO { "video" } else { "audio" }
        ),
    );
    if as_set.media_type == AVMEDIA_TYPE_VIDEO
        && as_set.max_frame_rate.num != 0
        && as_set.ambiguous_frame_rate == 0
        && av_cmp_q(as_set.min_frame_rate, as_set.max_frame_rate) < 0
    {
        let _ = avio_printf(
            out,
            format_args!(
                " maxFrameRate=\"{}/{}\"",
                as_set.max_frame_rate.num, as_set.max_frame_rate.den
            ),
        );
    } else if as_set.media_type == AVMEDIA_TYPE_VIDEO
        && as_set.max_frame_rate.num != 0
        && as_set.ambiguous_frame_rate == 0
        && av_cmp_q(as_set.min_frame_rate, as_set.max_frame_rate) == 0
    {
        let _ = avio_printf(
            out,
            format_args!(
                " frameRate=\"{}/{}\"",
                as_set.max_frame_rate.num, as_set.max_frame_rate.den
            ),
        );
    }
    if as_set.media_type == AVMEDIA_TYPE_VIDEO {
        let _ = avio_printf(
            out,
            format_args!(
                " maxWidth=\"{}\" maxHeight=\"{}\"",
                as_set.max_width, as_set.max_height
            ),
        );
        let _ = avio_printf(
            out,
            format_args!(r##" par="{}:{}""##, as_set.par.num, as_set.par.den),
        );
    }
    if let Some(lang) = av_dict_get(as_set.metadata.as_ref(), "language", None, 0)
        .and_then(|e| e.value.clone())
    {
        let escaped = xmlescape(&lang);
        let _ = avio_printf(out, format_args!(" lang=\"{}\"", escaped));
    }
    let _ = avio_printf(out, format_args!(">\n"));

    if final_ == 0
        && c.ldash != 0
        && as_set.max_frag_duration != 0
        && c.profile & MPD_PROFILE_DVB == 0
    {
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t<Resync dT=\"{}\" type=\"0\"/>\n",
                as_set.max_frag_duration
            ),
        );
    }
    if as_set.trick_idx >= 0 {
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t<EssentialProperty id=\"{}\" schemeIdUri=\"http://dashif.org/guidelines/trickmode\" value=\"{}\"/>\n",
                as_set.id, as_set.trick_idx
            ),
        );
    }
    if let Some(role) = av_dict_get(as_set.metadata.as_ref(), "role", None, 0)
        .and_then(|e| e.value.clone())
    {
        let escaped = xmlescape(&role);
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t<Role schemeIdUri=\"urn:mpeg:dash:role:2011\" value=\"{}\"/>\n",
                escaped
            ),
        );
    }
    if let Some(descriptor) = &as_set.descriptor {
        let _ = avio_printf(out, format_args!("\t\t\t{}\n", descriptor));
    }
    for i in 0..s.streams.len() {
        {
            let c_ref = &*c;
            let os = &c_ref.streams[i];
            if os.as_idx - 1 != as_index {
                continue;
            }
            let st = &s.streams[i];
            let bandwidth_str: String;
            if os.bit_rate > 0 {
                bandwidth_str = format!(" bandwidth=\"{}\"", os.bit_rate);
            } else if final_ != 0 {
                let mut average_bit_rate = 0;
                if c_ref.total_duration > 0 {
                    average_bit_rate = (os.pos * 8 * AV_TIME_BASE / c_ref.total_duration) as i32;
                }
                bandwidth_str = format!(" bandwidth=\"{}\"", average_bit_rate);
            } else if os.first_segment_bit_rate > 0 {
                bandwidth_str = format!(" bandwidth=\"{}\"", os.first_segment_bit_rate);
            } else {
                bandwidth_str = String::new();
            }

            if as_set.media_type == AVMEDIA_TYPE_VIDEO {
                let _ = avio_printf(
                    out,
                    format_args!(
                        "\t\t\t<Representation id=\"{}\" mimeType=\"video/{}\" codecs=\"{}\"{} width=\"{}\" height=\"{}\"",
                        i,
                        os.format_name.unwrap_or(""),
                        os.codec_str,
                        bandwidth_str,
                        st.codecpar.width,
                        st.codecpar.height
                    ),
                );
                if st.codecpar.field_order == rustmpeg_codec_core::codec_par::field_order::UNKNOWN
                {
                    let _ = avio_printf(out, format_args!(" scanType=\"unknown\""));
                } else if st.codecpar.field_order
                    != rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE
                {
                    let _ = avio_printf(out, format_args!(" scanType=\"interlaced\""));
                }
                let _ = avio_printf(
                    out,
                    format_args!(r##" sar="{}:{}""##, os.sar.num, os.sar.den),
                );
                if st.avg_frame_rate.num != 0
                    && av_cmp_q(as_set.min_frame_rate, as_set.max_frame_rate) < 0
                {
                    let _ = avio_printf(
                        out,
                        format_args!(
                            " frameRate=\"{}/{}\"",
                            st.avg_frame_rate.num, st.avg_frame_rate.den
                        ),
                    );
                }
                if as_set.trick_idx >= 0 {
                    let tas = &c_ref.as_sets[as_set.trick_idx as usize];
                    if as_set.ambiguous_frame_rate == 0 && tas.ambiguous_frame_rate == 0 {
                        let playout =
                            av_div_q(tas.min_frame_rate, as_set.min_frame_rate).q2d() as i32;
                        let _ = avio_printf(
                            out,
                            format_args!(" maxPlayoutRate=\"{}\"", playout.max(1)),
                        );
                    }
                }
                if os.coding_dependency == 0 {
                    let _ = avio_printf(out, format_args!(" codingDependency=\"false\""));
                }
                let _ = avio_printf(out, format_args!(">\n"));
            } else {
                let _ = avio_printf(
                    out,
                    format_args!(
                        "\t\t\t<Representation id=\"{}\" mimeType=\"audio/{}\" codecs=\"{}\"{} audioSamplingRate=\"{}\">\n",
                        i,
                        os.format_name.unwrap_or(""),
                        os.codec_str,
                        bandwidth_str,
                        st.codecpar.sample_rate
                    ),
                );
                let _ = avio_printf(
                    out,
                    format_args!(
                        "\t\t\t\t<AudioChannelConfiguration schemeIdUri=\"urn:mpeg:dash:23003:3:audio_channel_configuration:2011\" value=\"{}\" />\n",
                        st.codecpar.ch_layout.nb_channels
                    ),
                );
            }
        }
        if final_ == 0 && c.write_prft != 0 {
            let os = &c.streams[i];
            if !os.producer_reference_time_str.is_empty() {
                let _ = avio_printf(
                    out,
                    format_args!(
                        "\t\t\t\t<ProducerReferenceTime id=\"{}\" inband=\"true\" type=\"{}\" wallClockTime=\"{}\" presentationTime=\"{}\">\n",
                        i,
                        if os.producer_reference_time.flags != 0 { "captured" } else { "encoder" },
                        os.producer_reference_time_str,
                        c.presentation_time_offset
                    ),
                );
                let _ = avio_printf(
                    out,
                    format_args!(
                        "\t\t\t\t\t<UTCTiming schemeIdUri=\"urn:mpeg:dash:utc:http-xsdate:2014\" value=\"{}\"/>\n",
                        c.utc_timing_url.clone().unwrap_or_default()
                    ),
                );
                let _ = avio_printf(out, format_args!("\t\t\t\t</ProducerReferenceTime>\n"));
            }
        }
        if final_ == 0
            && c.ldash != 0
            && c.streams[i].gop_size != 0
            && c.streams[i].frag_type != FRAG_TYPE_NONE
            && c.profile & MPD_PROFILE_DVB == 0
            && (c.streams[i].frag_type != FRAG_TYPE_DURATION
                || c.streams[i].frag_duration != c.streams[i].seg_duration)
        {
            let os = &c.streams[i];
            let _ = avio_printf(
                out,
                format_args!("\t\t\t\t<Resync dT=\"{}\" type=\"1\"/>\n", os.gop_size),
            );
        }
        output_segment_list(c, s, io, out, i as i32, final_);
        let _ = avio_printf(out, format_args!("\t\t\t</Representation>\n"));
    }
    let _ = avio_printf(out, format_args!("\t\t</AdaptationSet>\n"));
    Ok(())
}

/// `output_segment_list` (dashenc.c).
fn output_segment_list(
    c: &mut DASHContext,
    s: &AVFormatContext,
    io: &mut dyn DashIo,
    out: &mut dyn AvioWrite,
    representation_id: i32,
    final_: i32,
) {
    let i = representation_id as usize;
    let use_template = c.use_template;
    let use_timeline = c.use_timeline;
    let streaming = c.streaming;
    let single_file = c.single_file;
    let lhls = c.lhls;
    let presentation_time_offset = c.presentation_time_offset;
    let window_size = c.window_size;
    let start_time_s = c.start_time_s;
    let hls_playlist = c.hls_playlist;
    let dirname = c.dirname.clone();
    let (start_index, start_number) = get_start_index_number(&c.streams[i], window_size);

    let os = &mut c.streams[i];
    if use_template != 0 {
        let timescale = if use_timeline != 0 {
            os.ctx
                .as_ref()
                .map_or(AV_TIME_BASE as i32, |ctx| ctx.streams[0].time_base.den)
        } else {
            AV_TIME_BASE as i32
        };
        let _ = avio_printf(
            out,
            format_args!("\t\t\t\t<SegmentTemplate timescale=\"{}\" ", timescale),
        );
        if use_timeline == 0 {
            let _ = avio_printf(out, format_args!("duration=\"{}\" ", os.seg_duration));
            if streaming != 0 && os.availability_time_offset != 0.0 {
                let _ = avio_printf(
                    out,
                    format_args!(
                        "availabilityTimeOffset=\"{:.3}\" ",
                        os.availability_time_offset
                    ),
                );
            }
        }
        if streaming != 0 && os.availability_time_offset != 0.0 && final_ == 0 {
            let _ = avio_printf(out, format_args!("availabilityTimeComplete=\"false\" "));
        }
        let init_seg_name = os.init_seg_name.clone().unwrap_or_default();
        let media_seg_name = os.media_seg_name.clone().unwrap_or_default();
        let _ = avio_printf(
            out,
            format_args!(
                "initialization=\"{}\" media=\"{}\" startNumber=\"{}\"",
                init_seg_name,
                media_seg_name,
                if use_timeline != 0 { start_number } else { 1 }
            ),
        );
        if presentation_time_offset != 0 {
            let _ = avio_printf(
                out,
                format_args!(" presentationTimeOffset=\"{}\"", presentation_time_offset),
            );
        }
        let _ = avio_printf(out, format_args!(">\n"));
        if use_timeline != 0 {
            let mut cur_time: i64 = 0;
            let _ = avio_printf(out, format_args!("\t\t\t\t\t<SegmentTimeline>\n"));
            let mut j = start_index as usize;
            while j < os.nb_segments as usize {
                let seg = &os.segments[j];
                let mut repeat = 0usize;
                let _ = avio_printf(out, format_args!("\t\t\t\t\t\t<S "));
                if j == start_index as usize || seg.time != cur_time {
                    cur_time = seg.time;
                    let _ = avio_printf(out, format_args!("t=\"{}\" ", seg.time));
                }
                let _ = avio_printf(out, format_args!("d=\"{}\" ", seg.duration));
                while j + repeat + 1 < os.nb_segments as usize
                    && os.segments[j + repeat + 1].duration == seg.duration
                    && os.segments[j + repeat + 1].time
                        == os.segments[j + repeat].time + os.segments[j + repeat].duration
                {
                    repeat += 1;
                }
                if repeat > 0 {
                    let _ = avio_printf(out, format_args!("r=\"{}\" ", repeat));
                }
                let _ = avio_printf(out, format_args!("/>\n"));
                j += 1 + repeat;
                cur_time += (1 + repeat) as i64 * seg.duration;
            }
            let _ = avio_printf(out, format_args!("\t\t\t\t\t</SegmentTimeline>\n"));
        }
        let _ = avio_printf(out, format_args!("\t\t\t\t</SegmentTemplate>\n"));
    } else if single_file != 0 {
        let _ = avio_printf(
            out,
            format_args!("\t\t\t\t<BaseURL>{}</BaseURL>\n", os.initfile),
        );
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t\t<SegmentList timescale=\"{}\" duration=\"{}\" startNumber=\"{}\">\n",
                AV_TIME_BASE,
                os.seg_duration.min(os.last_duration),
                start_number
            ),
        );
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t\t\t<Initialization range=\"{}-{}\" />\n",
                os.init_start_pos,
                os.init_start_pos + i64::from(os.init_range_length) - 1
            ),
        );
        for j in start_index as usize..os.nb_segments as usize {
            let seg = &os.segments[j];
            let _ = avio_printf(
                out,
                format_args!(
                    "\t\t\t\t\t<SegmentURL mediaRange=\"{}-{}\" ",
                    seg.start_pos,
                    seg.start_pos + i64::from(seg.range_length) - 1
                ),
            );
            if seg.index_length != 0 {
                let _ = avio_printf(
                    out,
                    format_args!(
                        "indexRange=\"{}-{}\" ",
                        seg.start_pos,
                        seg.start_pos + i64::from(seg.index_length) - 1
                    ),
                );
            }
            let _ = avio_printf(out, format_args!("/>\n"));
        }
        let _ = avio_printf(out, format_args!("\t\t\t\t</SegmentList>\n"));
    } else {
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t\t<SegmentList timescale=\"{}\" duration=\"{}\" startNumber=\"{}\">\n",
                AV_TIME_BASE,
                os.seg_duration.min(os.last_duration),
                start_number
            ),
        );
        let _ = avio_printf(
            out,
            format_args!(
                "\t\t\t\t\t<Initialization sourceURL=\"{}\" />\n",
                os.initfile
            ),
        );
        for j in start_index as usize..os.nb_segments as usize {
            let seg = &os.segments[j];
            let _ = avio_printf(
                out,
                format_args!("\t\t\t\t\t<SegmentURL media=\"{}\" />\n", seg.file),
            );
        }
        let _ = avio_printf(out, format_args!("\t\t\t\t</SegmentList>\n"));
    }
    if lhls == 0 || final_ != 0 {
        write_hls_media_playlist(
            os,
            s,
            io,
            hls_playlist,
            window_size,
            start_time_s,
            single_file,
            &dirname,
            representation_id,
            final_,
            None,
        );
    }
}

/// `write_hls_media_playlist` (dashenc.c). The C builds the m3u8 HTTP options
/// from the `DASHContext`; the local file/memory backends ignore them, so an
/// empty dict is passed (documented limit).
#[allow(clippy::too_many_arguments)]
fn write_hls_media_playlist(
    os: &mut OutputStream,
    _s: &AVFormatContext,
    io: &mut dyn DashIo,
    hls_playlist: i32,
    window_size: i32,
    start_time_s: i64,
    single_file: i32,
    dirname: &str,
    representation_id: i32,
    final_: i32,
    prefetch_url: Option<&str>,
) {
    let timescale = os
        .ctx
        .as_ref()
        .map_or(0, |ctx| ctx.streams[0].time_base.den);
    let (start_index, start_number) = get_start_index_number(os, window_size);

    if hls_playlist == 0 || start_index >= os.nb_segments || os.segment_type != SEGMENT_TYPE_MP4 {
        return;
    }

    let filename_hls = get_hls_playlist_name(Some(dirname), representation_id);
    let use_rename = dash_find_protocol_name(dirname) == Some("file");
    let temp_filename_hls = if use_rename {
        format!("{}.tmp", filename_hls)
    } else {
        filename_hls.clone()
    };

    let m3u8 = match io.io_open_write(&temp_filename_hls, None) {
        Ok(w) => w,
        Err(_) => return, // handle_io_open_error
    };
    let mut out = m3u8;

    let mut target_duration = 0;
    for j in start_index as usize..os.nb_segments as usize {
        let seg = &os.segments[j];
        let duration = seg.duration as f64 / timescale as f64;
        if target_duration as f64 <= duration {
            target_duration = duration.round_ties_even() as i32;
        }
    }

    ff_hls_write_playlist_header(
        &mut *out,
        6,
        -1,
        target_duration,
        i64::from(start_number),
        PLAYLIST_TYPE_NONE,
        0,
    );

    ff_hls_write_init_file(
        &mut *out,
        &os.initfile,
        single_file,
        i64::from(os.init_range_length),
        os.init_start_pos,
    );

    let mut prog_date_time: f64 = 0.0;
    for j in start_index as usize..os.nb_segments as usize {
        if prog_date_time.abs() < 1e-7 {
            if os.nb_segments == 1 {
                prog_date_time = start_time_s as f64;
            } else {
                prog_date_time = os.segments[j].prog_date_time;
            }
        }
        os.segments[j].prog_date_time = prog_date_time;
        let duration = os.segments[j].duration as f64 / timescale as f64;
        let range_length = i64::from(os.segments[j].range_length);
        let start_pos = os.segments[j].start_pos;
        let file = if single_file != 0 {
            os.initfile.clone()
        } else {
            os.segments[j].file.clone()
        };
        let ret = ff_hls_write_file_entry(
            &mut *out,
            0,
            single_file,
            duration,
            0,
            range_length,
            start_pos,
            None,
            Some(&file),
            Some(&mut prog_date_time),
            0,
        );
        if ret < 0 {
            // av_log(os->ctx, AV_LOG_WARNING, "ff_hls_write_file_entry get error\n");
        }
    }

    if let Some(prefetch_url) = prefetch_url {
        let _ = avio_printf(&mut *out, format_args!("#EXT-X-PREFETCH:{}\n", prefetch_url));
    }

    if final_ != 0 {
        ff_hls_write_end_list(&mut *out);
    }

    let _ = out.avio_flush();
    drop(out);

    if use_rename {
        let _ = io.rename(&temp_filename_hls, &filename_hls);
    }
}

// ---------------------------------------------------------------------------
// OutputFormat trait
// ---------------------------------------------------------------------------

impl OutputFormat for DashMuxer {
    fn name(&self) -> &'static str {
        "dash"
    }

    fn long_name(&self) -> &'static str {
        "DASH Muxer"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if !self.initialized {
            self.dash_init(ctx)?;
            self.initialized = true;
        }
        self.dash_write_header(ctx)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.dash_write_packet(ctx, pkt)
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let ret = self.dash_write_trailer(ctx);
        self.dash_free();
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn write_time_str(time: i64) -> String {
        let mut io = MemoryIo::new_writable();
        write_time(&mut io, time);
        String::from_utf8(io.into_bytes()).unwrap()
    }

    #[test]
    fn write_time_values() {
        // C: "%d.%dS" with fractions / (AV_TIME_BASE / 10) -> tenths of a second
        assert_eq!(write_time_str(0), "PT0.0S");
        assert_eq!(write_time_str(1_500_000), "PT1.5S");
        assert_eq!(write_time_str(61_000_000), "PT1M1.0S");
        assert_eq!(write_time_str(3_661_000_000), "PT1H1M1.0S");
        assert_eq!(write_time_str(90_000_000), "PT1M30.0S");
        // negative truncates toward zero (seconds=-1, fractions/100000=-5)
        assert_eq!(write_time_str(-1_500_000), "PT-1.-5S");
    }

    #[test]
    fn add_segment_clamp_and_index_correction() {
        let mut os = OutputStream::default();
        os.segment_index = 1; // dash_init sets this before the first segment
        // negative time clamps to 0 and reduces the duration (edit-list cut)
        add_segment(&mut os, "a.webm", -1024, 96256, 0, 100, 0, -1);
        assert_eq!(os.nb_segments, 1);
        assert_eq!(os.segments[0].time, 0);
        assert_eq!(os.segments[0].duration, 95232);
        assert_eq!(os.segments[0].file, "a.webm");
        assert_eq!(os.segment_index, 2);
        // index correction: next_exp_index above the running index
        add_segment(&mut os, "b.webm", 0, 100, 100, 100, 0, 5);
        assert_eq!(os.segment_index, 5);
        assert_eq!(os.nb_segments, 2);
    }

    #[test]
    fn strcspn_and_c_strtol() {
        assert_eq!(strcspn("abc,def", ","), 3);
        assert_eq!(strcspn("abc", ","), 3);
        assert_eq!(strcspn("a b,c", " ,"), 1);
        assert_eq!(strcspn("", ","), 0);
        assert_eq!(c_strtol("42", 10), Some(42));
        assert_eq!(c_strtol("-7", 10), Some(-7));
        assert_eq!(c_strtol("+3", 10), Some(3));
        assert_eq!(c_strtol("abc", 10), None);
        assert_eq!(c_strtol("  12x", 10), Some(12));
        assert_eq!(c_strtol("", 10), None);
        assert_eq!(c_strtol("ff", 16), Some(255));
    }

    #[test]
    fn civil_date_conversion() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_000), (2022, 1, 8));
        assert_eq!(gmtime_utc(0), Some((1970, 1, 1, 0, 0, 0)));
        assert_eq!(gmtime_utc(1_700_000_000), Some((2023, 11, 14, 22, 13, 20)));
        assert_eq!(gmtime_utc(86_400), Some((1970, 1, 2, 0, 0, 0)));
        // out-of-range year -> gmtime_r NULL -> empty string. i64::MAX
        // *seconds* overflows the C int year; i64::MAX microseconds is only
        // year 294247 (fits), so format_date succeeds for it.
        assert_eq!(gmtime_utc(i64::MAX), None);
        assert_eq!(format_date(i64::MAX), "294247-01-10T04:00:54.775Z");
    }

    #[test]
    fn format_date_utc() {
        assert_eq!(format_date(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(format_date(1_500_000), "1970-01-01T00:00:01.500Z");
        assert_eq!(format_date(1_700_000_000_000_000), "2023-11-14T22:13:20.000Z");
        assert_eq!(format_date(-1_500), "1970-01-01T00:00:00.-01Z");
    }

    #[test]
    fn tmpl_params_buffer_truncation() {
        // buffer_size 8: "abcdefgh" fits 7 chars + NUL; the tail is dropped
        assert_eq!(fill_tmpl_params_sized("abcdefghij", 8, 0, 0, 0, 0), "abcdefg");
        // substitution respects the buffer bound
        assert_eq!(fill_tmpl_params_sized("$Number%05d$", 6, 0, 7, 0, 0), "00007");
        assert_eq!(fill_tmpl_params_sized("", 10, 0, 0, 0, 0), "");
        assert_eq!(fill_tmpl_params_sized("x", 0, 0, 0, 0, 0), "");
    }

    #[test]
    fn dash_read_tmpl_id_kinds() {
        assert_eq!(dash_read_tmpl_id("$$x", 0), (TmplId::Escape, None, 2));
        assert_eq!(
            dash_read_tmpl_id("$RepresentationID$x", 0),
            (TmplId::RepId, None, 18)
        );
        assert_eq!(dash_read_tmpl_id("$Number$", 0), (TmplId::Number, None, 8));
        assert_eq!(
            dash_read_tmpl_id("$Number%05d$", 0),
            (TmplId::Number, Some(5), 12)
        );
        assert_eq!(dash_read_tmpl_id("$Time$", 0), (TmplId::Time, None, 6));
        assert_eq!(dash_read_tmpl_id("$Bandwidth$", 0), (TmplId::Bandwidth, None, 11));
        assert_eq!(dash_read_tmpl_id("$Foo$", 0), (TmplId::Undefined, None, 1));
        // bad format tag -> undefined
        assert_eq!(dash_read_tmpl_id("$Number%055d$", 0), (TmplId::Undefined, None, 1));
    }

    #[test]
    fn prft_side_data_layout() {
        let p = AVProducerReferenceTime {
            wallclock: 1_700_000_000_000_000,
            flags: 24,
        };
        let b = prft_to_bytes(&p);
        assert_eq!(b.len(), AV_PRODUCER_REFERENCE_TIME_SIZE);
        assert_eq!(prft_from_bytes(&b), p);
        assert_eq!(&b[0..8], &p.wallclock.to_le_bytes());
        assert_eq!(&b[8..12], &p.flags.to_le_bytes());
        assert_eq!(&b[12..16], &[0u8; 4]);
    }
}

