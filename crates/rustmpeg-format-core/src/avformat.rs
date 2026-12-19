//! `libavformat/avformat.c` -- format-context, program, chapter and
//! stream-group helpers shared by muxers and demuxers (FFmpeg release/9.1).
//!
//! Ported literally (C state split into Rust structs):
//! - `ff_free_stream`, `ff_remove_stream`
//! - `ff_free_stream_group`, `ff_remove_stream_group`
//! - `ff_flush_packet_queue`
//! - `avformat_free_context`
//! - `stream_params_copy` (private), [`ff_stream_clone`]
//! - [`avformat_stream_group_name`]
//! - [`av_new_program`], [`av_program_add_stream_index2`],
//!   [`av_program_add_stream_index`], [`av_program_copy`],
//!   [`av_find_program_from_stream`]
//! - [`av_find_default_stream_index`], [`av_find_best_stream`]
//! - `match_stream_specifier` (private), [`avformat_match_stream_specifier`]
//! - [`av_guess_sample_aspect_ratio`], [`av_guess_frame_rate`],
//!   [`avpriv_set_pts_info`]
//! - [`ff_copy_whiteblacklists`], [`ff_is_intra_only`],
//!   [`ff_format_set_url`]
//!
//! # Documented skips
//!
//! * `ff_find_decoder` -- format-core has no codec registry (the decoders
//!   live in `rustmpeg-codecs-*`). [`av_find_best_stream`] therefore models
//!   the upstream `decoder_ret == NULL` call: no decoder is looked up and
//!   `AVERROR_DECODER_NOT_FOUND` can never replace the return value.
//! * `ff_format_check_set_url` -- needs `ff_url_decompose()` from url.c,
//!   which is not part of the local URL model.
//! * `ff_format_io_close` -- needs the `AVIOContext **` ownership and the
//!   `io_close2` callback of AVFormatContext, neither of which the local
//!   model carries.
//! * `avformat_free_context`'s `oformat->deinit`, `av_opt_free` calls:
//!   AVOptions are not attached to the context in this workspace. The
//!   function clears every owned field the local model has; the C caller
//!   additionally frees the context itself, which in Rust is `drop`.
//! * `stream_params_copy` copies `AVStream.metadata`, which is the
//!   crate-wide `Vec<(String, String)>` AVDictionary stand-in; the C
//!   `av_dict_copy` is a `clone` here.
//! * `ff_free_stream`'s parser/codec context/BSF/index/probe buffers and
//!   `ff_free_stream_group`'s `AVClass`/option state have no local
//!   counterpart; the fields that do exist are cleared exactly as in C.
//! * `strtol()` is modelled as a 64-bit `long` (LP64). On Windows C `long`
//!   is 32 bits, so stream specifiers with numbers beyond 32 bits truncate
//!   one step earlier upstream; ordinary specifiers are identical.

use crate::context::{AVFormatContext, AVStream, discard, disposition};
use crate::demux::pts_wrap_behavior;
use crate::errno::{EEXIST, EINVAL};
use crate::format::media_type;
use crate::packet_list::ff_packet_list_free;
use rustmpeg_codec_core::codec_desc::{
    AV_CODEC_PROP_ENHANCEMENT, AV_CODEC_PROP_FIELDS, AV_CODEC_PROP_INTRA_ONLY,
    avcodec_descriptor_get,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::{AVPacketSideData, av_packet_alloc, av_packet_ref};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_STREAM_NOT_FOUND, averror};
use rustmpeg_util::log::{AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_WARNING, av_log};
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_NONE;
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational, av_reduce};

// ---------------------------------------------------------------------------
// Constants (avformat.h)
// ---------------------------------------------------------------------------

/// `AV_PROGRAM_RUNNING`.
pub const AV_PROGRAM_RUNNING: i32 = 1;

/// `AVFMT_PROGCOPY_*` flags of `av_program_copy()`.
pub mod progcopy {
    /// Match streams using the stream id (`AVFMT_PROGCOPY_MATCH_BY_ID`).
    pub const MATCH_BY_ID: i32 = 1 << 0;
    /// Match streams using the stream index (`AVFMT_PROGCOPY_MATCH_BY_INDEX`).
    pub const MATCH_BY_INDEX: i32 = 1 << 1;
    /// Overwrite a pre-existing program with the same id
    /// (`AVFMT_PROGCOPY_OVERWRITE`).
    pub const OVERWRITE: i32 = 1 << 8;
}

/// `enum AVStreamGroupParamsType`.
pub mod stream_group_params {
    pub const NONE: i32 = 0;
    pub const IAMF_AUDIO_ELEMENT: i32 = 1;
    pub const IAMF_MIX_PRESENTATION: i32 = 2;
    pub const TILE_GRID: i32 = 3;
    pub const LCEVC: i32 = 4;
    pub const TREF: i32 = 5;
    pub const DOLBY_VISION: i32 = 6;
    pub const GAIN_MAP: i32 = 7;
    pub const ALPHA: i32 = 8;
}

/// `enum AVStreamGroupEntryType`.
pub mod stream_group_entry_type {
    pub const STREAM: i32 = 0;
    pub const STREAM_GROUP: i32 = 1;
}

// ---------------------------------------------------------------------------
// Program / chapter / stream-group models
// ---------------------------------------------------------------------------

/// `AVProgram` (avformat.h).
#[derive(Debug, Clone, Default)]
pub struct AVProgram {
    pub id: i32,
    pub flags: i32,
    pub discard: i32,
    /// `stream_index` (the `unsigned int` array).
    pub stream_index: Vec<u32>,
    /// `metadata` (the crate's AVDictionary stand-in).
    pub metadata: Vec<(String, String)>,
    pub program_num: i32,
    pub pmt_pid: i32,
    pub pcr_pid: i32,
    pub pmt_version: i32,
    pub start_time: i64,
    pub end_time: i64,
    pub pts_wrap_reference: i64,
    pub pts_wrap_behavior: i32,
}

/// `AVChapter` (avformat.h).
#[derive(Debug, Clone, Default)]
pub struct AVChapter {
    pub id: i64,
    pub time_base: AVRational,
    pub start: i64,
    pub end: i64,
    /// `metadata` (the crate's AVDictionary stand-in).
    pub metadata: Vec<(String, String)>,
}

/// `AVStreamGroupEntry`: a member stream or a member stream group. The C
/// union of pointers is modelled by the index in the owning context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AVStreamGroupEntry {
    /// `AV_STREAM_GROUP_ENTRY_STREAM`: index into `AVFormatContext.streams`.
    Stream(u32),
    /// `AV_STREAM_GROUP_ENTRY_STREAM_GROUP`: index into
    /// `AVFormatContext.stream_groups`.
    StreamGroup(u32),
}

impl AVStreamGroupEntry {
    /// The C `type` field.
    #[must_use]
    pub fn type_(&self) -> i32 {
        match self {
            Self::Stream(_) => stream_group_entry_type::STREAM,
            Self::StreamGroup(_) => stream_group_entry_type::STREAM_GROUP,
        }
    }
}

/// One `AVStreamGroupTileGrid.offsets` entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVStreamGroupTileGridOffset {
    /// Index of the stream in the group this tile references.
    pub idx: u32,
    /// Offset in pixels from the left edge of the canvas.
    pub horizontal: i32,
    /// Offset in pixels from the top edge of the canvas.
    pub vertical: i32,
}

/// `AVStreamGroupTileGrid` (avformat.h), minus the `AVClass` and the
/// deprecated `coded_side_data` array is kept as an owned vector.
#[derive(Debug, Clone, Default)]
pub struct AVStreamGroupTileGrid {
    pub nb_tiles: u32,
    pub coded_width: i32,
    pub coded_height: i32,
    pub offsets: Vec<AVStreamGroupTileGridOffset>,
    pub background: [u8; 4],
    pub horizontal_offset: i32,
    pub vertical_offset: i32,
    pub width: i32,
    pub height: i32,
    /// Deprecated `coded_side_data` (freed with the group upstream).
    pub coded_side_data: Vec<AVPacketSideData>,
}

/// `AVStreamGroupLayeredVideo` (avformat.h).
#[derive(Debug, Clone, Copy, Default)]
pub struct AVStreamGroupLayeredVideo {
    /// Index of the enhancement layer stream in the group.
    pub el_index: u32,
    pub width: i32,
    pub height: i32,
}

/// `AVStreamGroupTREF` (avformat.h).
#[derive(Debug, Clone, Copy, Default)]
pub struct AVStreamGroupTREF {
    /// Index of the metadata stream in the group.
    pub metadata_index: u32,
}

/// The `AVStreamGroup.params` union.
#[derive(Debug, Clone, Default)]
pub enum StreamGroupParams {
    /// No payload.
    #[default]
    None,
    /// `iamf_audio_element`. libavutil/iamf is not ported, so the payload is
    /// not modelled (it is owned RAII data upstream).
    IamfAudioElement,
    /// `iamf_mix_presentation` (same limit as [`Self::IamfAudioElement`]).
    IamfMixPresentation,
    /// `tile_grid`.
    TileGrid(AVStreamGroupTileGrid),
    /// `layered_video` (also used by LCEVC/Dolby Vision/gain map/alpha).
    LayeredVideo(AVStreamGroupLayeredVideo),
    /// `tref`.
    Tref(AVStreamGroupTREF),
}

/// `AVStreamGroup` (avformat.h).
#[derive(Debug, Clone, Default)]
pub struct AVStreamGroup {
    pub index: u32,
    /// Group type-specific group id.
    pub id: i64,
    /// `enum AVStreamGroupParamsType`.
    pub type_: i32,
    /// The `params` union.
    pub params: StreamGroupParams,
    /// `metadata` (the crate's AVDictionary stand-in).
    pub metadata: Vec<(String, String)>,
    pub disposition: i32,
    /// `entries` (the deprecated `streams` array is the `Stream` subset).
    pub entries: Vec<AVStreamGroupEntry>,
    pub codecpar: AVCodecParameters,
    pub coded_side_data: Vec<AVPacketSideData>,
    pub priv_data: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Stream / group lifetime
// ---------------------------------------------------------------------------

/// `ff_free_stream()`: release everything the local `AVStream` model owns.
///
/// The C function also closes the parser, codec context, BSF, index entries,
/// probe buffer, parse packet and extract-extradata BSF; those members do
/// not exist in the local model. In C `*pst` is set to NULL; the Rust caller
/// keeps the cleared value (normally dropping it).
pub fn ff_free_stream(st: &mut AVStream) {
    // if (st->attached_pic.data) av_packet_unref(&st->attached_pic);
    st.attached_pic = None;
    // av_dict_free(&st->metadata);
    st.metadata.clear();
    // avcodec_parameters_free(&st->codecpar);
    st.codecpar = AVCodecParameters::default();
    // av_freep(&st->priv_data);
    st.priv_data.clear();
}

/// `ff_free_stream_group()`: release the local `AVStreamGroup` payload.
pub fn ff_free_stream_group(stg: &mut AVStreamGroup) {
    // for (i < nb_entries) av_freep(&stg->entries[i]); av_freep(&stg->entries);
    stg.entries.clear();
    // av_packet_side_data_free(&stg->coded_side_data, ...);
    stg.coded_side_data.clear();
    // av_dict_free(&stg->metadata);
    stg.metadata.clear();
    // av_freep(&stg->priv_data);
    stg.priv_data.clear();
    match std::mem::take(&mut stg.params) {
        StreamGroupParams::None
        | StreamGroupParams::IamfAudioElement
        | StreamGroupParams::IamfMixPresentation
        | StreamGroupParams::Tref(_)
        | StreamGroupParams::LayeredVideo(_) => {}
        StreamGroupParams::TileGrid(mut tile_grid) => {
            // av_opt_free(tile_grid); av_freep(&tile_grid->offsets);
            tile_grid.offsets.clear();
            // av_packet_side_data_free(&tile_grid->coded_side_data, ...);
            tile_grid.coded_side_data.clear();
        }
    }
}

/// `ff_remove_stream()`: free the last stream.
///
/// C asserts `s->nb_streams > 0` and `s->streams[s->nb_streams - 1] == st`.
/// The port takes the index and asserts it is the last one; the cleared
/// stream is returned (C sets the array slot to NULL).
pub fn ff_remove_stream(s: &mut AVFormatContext, index: usize) -> AVStream {
    assert!(!s.streams.is_empty());
    assert_eq!(index, s.streams.len() - 1);
    let mut st = s.streams.pop().unwrap();
    ff_free_stream(&mut st);
    st
}

/// `ff_remove_stream_group()`: free the last stream group.
pub fn ff_remove_stream_group(s: &mut AVFormatContext, index: usize) -> AVStreamGroup {
    assert!(!s.stream_groups.is_empty());
    assert_eq!(index, s.stream_groups.len() - 1);
    let mut stg = s.stream_groups.pop().unwrap();
    ff_free_stream_group(&mut stg);
    stg
}

/// `ff_flush_packet_queue()`: drop the parse queue, packet buffer and raw
/// packet buffer of the context.
pub fn ff_flush_packet_queue(s: &mut AVFormatContext) {
    ff_packet_list_free(&mut s.parse_queue);
    ff_packet_list_free(&mut s.packet_buffer);
    ff_packet_list_free(&mut s.raw_packet_buffer);
    s.raw_packet_buffer_size = 0;
}

/// `avformat_free_context()`: release every owned member of the context.
///
/// The C function additionally deinitializes the output format, frees
/// AVOptions and the context itself; the Rust port leaves an empty context
/// that the caller drops.
pub fn avformat_free_context(s: &mut AVFormatContext) {
    for st in &mut s.streams {
        ff_free_stream(st);
    }
    for stg in &mut s.stream_groups {
        ff_free_stream_group(stg);
    }
    s.stream_groups.clear();
    s.streams.clear();

    for program in &mut s.programs {
        // av_dict_free(&program->metadata);
        program.metadata.clear();
        // av_freep(&program->stream_index);
        program.stream_index.clear();
    }
    s.programs.clear();

    // av_freep(&s->priv_data);
    s.priv_data.clear();
    // while (s->nb_chapters--) { av_dict_free(&chapters[i]->metadata); av_freep(&chapters[i]); }
    for chapter in &mut s.chapters {
        chapter.metadata.clear();
    }
    s.chapters.clear();
    // av_dict_free(&s->metadata);
    s.metadata = None;
    // av_dict_free(&si->id3v2_meta);
    s.id3v2_meta = None;
    // av_packet_free(&si->pkt); av_packet_free(&si->parse_pkt);
    s.pkt = None;
    s.parse_pkt = None;
    // ff_packet_list_free(&si->packet_buffer);
    ff_packet_list_free(&mut s.packet_buffer);
    // av_freep(&s->url); av_freep(&s->name);
    s.url.clear();
    // if (s->iformat) ff_flush_packet_queue(s);
    ff_flush_packet_queue(s);
}

// ---------------------------------------------------------------------------
// Stream cloning
// ---------------------------------------------------------------------------

/// `stream_params_copy()`: copy every stream parameter except the index.
fn stream_params_copy(dst: &mut AVStream, src: &AVStream) -> i32 {
    dst.id = src.id;
    dst.time_base = src.time_base;
    dst.start_time = src.start_time;
    dst.duration = src.duration;
    dst.nb_frames = src.nb_frames;
    dst.disposition = src.disposition;
    dst.discard = src.discard;
    dst.sample_aspect_ratio = src.sample_aspect_ratio;
    dst.avg_frame_rate = src.avg_frame_rate;
    dst.event_flags = src.event_flags;
    dst.r_frame_rate = src.r_frame_rate;
    dst.pts_wrap_bits = src.pts_wrap_bits;

    // av_dict_free(&dst->metadata); av_dict_copy(...)
    dst.metadata = src.metadata.clone();

    // avcodec_parameters_copy(dst->codecpar, src->codecpar)
    dst.codecpar = src.codecpar.clone();

    // av_packet_unref(&dst->attached_pic);
    dst.attached_pic = None;
    if let Some(src_pic) = &src.attached_pic {
        // if (src->attached_pic.data) av_packet_ref(...)
        let mut pic = av_packet_alloc();
        let ret = av_packet_ref(&mut pic, src_pic);
        if ret < 0 {
            return ret;
        }
        dst.attached_pic = Some(pic);
    }

    0
}

/// `ff_stream_clone()`: append a copy of `src` to `dst_ctx`.
///
/// Returns the index of the new stream (the C `AVStream *`), or `None` when
/// the copy failed and the stream was removed.
pub fn ff_stream_clone(dst_ctx: &mut AVFormatContext, src: &AVStream) -> Option<usize> {
    dst_ctx.new_stream();
    let index = dst_ctx.streams.len() - 1;

    let ret = stream_params_copy(&mut dst_ctx.streams[index], src);
    if ret < 0 {
        ff_remove_stream(dst_ctx, index);
        return None;
    }

    Some(index)
}

// ---------------------------------------------------------------------------
// Stream groups
// ---------------------------------------------------------------------------

/// `avformat_stream_group_name()`: the human-readable name of a stream
/// group type, or `None` where C returns NULL.
#[must_use]
pub fn avformat_stream_group_name(type_: i32) -> Option<&'static str> {
    match type_ {
        stream_group_params::IAMF_AUDIO_ELEMENT => Some("IAMF Audio Element"),
        stream_group_params::IAMF_MIX_PRESENTATION => Some("IAMF Mix Presentation"),
        stream_group_params::TILE_GRID => Some("Tile Grid"),
        stream_group_params::LCEVC => Some("LCEVC (Split video and enhancement)"),
        stream_group_params::TREF => Some("Track Reference"),
        stream_group_params::DOLBY_VISION => {
            Some("Dolby Vision (Split base and enhancement layer)")
        }
        stream_group_params::GAIN_MAP => Some("Gain Map (Split base rendition and gain map)"),
        stream_group_params::ALPHA => Some("Alpha (Split color and alpha channels)"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------

/// `av_new_program()`: find or allocate the program with `id`.
///
/// Returns the program pointer analogue (an index-preserving `&mut`); the
/// `program_ids_monotonic` bookkeeping is kept exactly.
pub fn av_new_program(ac: &mut AVFormatContext, id: i32) -> Option<&mut AVProgram> {
    av_log(None, AV_LOG_TRACE, &format!("new_program: id=0x{id:04x}\n"));

    let mut found: Option<usize> = None;
    if ac.programs.is_empty() {
        ac.program_ids_monotonic = true;
    } else if !ac.program_ids_monotonic || ac.programs[ac.programs.len() - 1].id >= id {
        for (i, program) in ac.programs.iter().enumerate() {
            if program.id == id {
                found = Some(i);
            }
        }
        if found.is_none() {
            ac.program_ids_monotonic = false;
        }
    }

    if let Some(i) = found {
        return ac.programs.get_mut(i);
    }

    let mut program = AVProgram::default();
    // av_mallocz() leaves everything zeroed; av_new_program sets:
    program.discard = discard::NONE;
    program.pmt_version = -1;
    program.id = id;
    program.pts_wrap_reference = AV_NOPTS_VALUE;
    program.pts_wrap_behavior = pts_wrap_behavior::IGNORE;
    program.start_time = AV_NOPTS_VALUE;
    program.end_time = AV_NOPTS_VALUE;
    ac.programs.push(program);
    ac.programs.last_mut()
}

/// `av_program_add_stream_index2()`: add stream `idx` to the program with id
/// `progid` (no-op if already present).
///
/// Returns 0 on success, `AVERROR(EINVAL)` for an unknown stream or program.
/// The `AVERROR(ENOMEM)` realloc failure cannot occur in Rust.
pub fn av_program_add_stream_index2(ac: &mut AVFormatContext, progid: i32, idx: u32) -> i32 {
    if idx as usize >= ac.streams.len() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "stream index {idx} is greater than stream count {}\n",
                ac.streams.len()
            ),
        );
        return averror(EINVAL);
    }

    for program in &mut ac.programs {
        if program.id != progid {
            continue;
        }
        if program.stream_index.contains(&idx) {
            return 0;
        }
        program.stream_index.push(idx);
        return 0;
    }

    av_log(
        None,
        AV_LOG_ERROR,
        &format!("no program with id {progid} found\n"),
    );
    averror(EINVAL)
}

/// `av_program_add_stream_index()`: the error-discarding wrapper.
pub fn av_program_add_stream_index(ac: &mut AVFormatContext, progid: i32, idx: u32) {
    let _ = av_program_add_stream_index2(ac, progid, idx);
}

/// Copy the public `AVProgram` fields set by `av_program_copy()`.
fn copy_program_public_fields(dst: &mut AVProgram, src: &AVProgram) {
    dst.id = src.id;
    dst.flags = src.flags;
    dst.discard = src.discard;
    dst.program_num = src.program_num;
    dst.pmt_pid = src.pmt_pid;
    dst.pcr_pid = src.pcr_pid;
    dst.pmt_version = src.pmt_version;
}

/// `av_program_copy()`: copy program `progid` from `src` to `dst`.
///
/// Flags are [`progcopy::MATCH_BY_ID`], [`progcopy::MATCH_BY_INDEX`] and
/// [`progcopy::OVERWRITE`]. Returns 0, `AVERROR(EINVAL)` (ambiguous or
/// missing program), `AVERROR(EEXIST)` (existing program, no overwrite) or
/// `AVERROR(ENOMEM)`.
pub fn av_program_copy(
    dst: &mut AVFormatContext,
    src: &AVFormatContext,
    progid: i32,
    flags: i32,
) -> i32 {
    let overwrite = flags & progcopy::OVERWRITE != 0;

    if flags & progcopy::MATCH_BY_ID != 0 && flags & progcopy::MATCH_BY_INDEX != 0 {
        return averror(EINVAL);
    }
    let mut match_attr: i32 = if flags & progcopy::MATCH_BY_ID != 0 {
        0
    } else if flags & progcopy::MATCH_BY_INDEX != 0 {
        1
    } else {
        -1
    };

    let mut src_prog: Option<usize> = None;
    for (i, program) in src.programs.iter().enumerate() {
        if program.id == progid {
            if src_prog.is_some() {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "multiple programs found in source with same id 0x{progid:04x}. Not copying.\n"
                    ),
                );
                return averror(EINVAL);
            }
            src_prog = Some(i);
        }
    }
    let Some(src_prog) = src_prog else {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("source program not found: id=0x{progid:04x}\n"),
        );
        return averror(EINVAL);
    };

    let mut idx: Option<usize> = None;
    for (i, program) in dst.programs.iter().enumerate() {
        if program.id == progid {
            if idx.is_some() {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "multiple programs found in target with same id 0x{progid:04x}. Not copying.\n"
                    ),
                );
                return averror(EINVAL);
            }
            idx = Some(i);
        }
    }

    if idx.is_some() && !overwrite {
        return averror(EEXIST);
    }

    av_log(
        None,
        AV_LOG_TRACE,
        &format!(
            "{} program: id=0x{progid:04x}\n",
            if idx.is_some() {
                "overwriting"
            } else {
                "copying"
            }
        ),
    );

    let dst_prog_id;
    if let Some(i) = idx {
        let dst_prog = &mut dst.programs[i];
        dst_prog.metadata.clear();
        dst_prog.stream_index.clear();
        copy_program_public_fields(dst_prog, &src.programs[src_prog]);
        dst_prog_id = dst_prog.id;
    } else {
        let Some(dst_prog) = av_new_program(dst, progid) else {
            return averror(crate::errno::ENOMEM);
        };
        copy_program_public_fields(dst_prog, &src.programs[src_prog]);
        dst_prog_id = dst_prog.id;
    }

    if match_attr == -1 && !src.streams.is_empty() {
        match_attr = 0;
        let mut i = 0;
        while i < src.streams.len() && match_attr == 0 {
            let src_id = src.streams[i].id;
            if src_id == 0 {
                match_attr = 1;
                break;
            }
            let mut j = i + 1;
            while j < src.streams.len() {
                if src_id == src.streams[j].id {
                    match_attr = 1;
                    break;
                }
                j += 1;
            }
            i += 1;
        }
    }

    for i in 0..dst.streams.len() {
        let dst_val = if match_attr != 0 {
            i as i32
        } else {
            dst.streams[i].id
        };

        for j in 0..src.programs[src_prog].stream_index.len() {
            let src_val = if match_attr != 0 {
                src.programs[src_prog].stream_index[j] as i32
            } else {
                let si = src.programs[src_prog].stream_index[j] as usize;
                src.streams[si].id
            };

            if dst_val == src_val {
                let ret = av_program_add_stream_index2(dst, dst_prog_id, i as u32);
                if ret < 0 {
                    return ret;
                }
            }
        }
    }

    // av_dict_copy(&dst_prog->metadata, src_prog->metadata, 0);
    if let Some(dst_prog) = dst.programs.iter_mut().find(|p| p.id == dst_prog_id) {
        dst_prog.metadata = src.programs[src_prog].metadata.clone();
    }

    0
}

/// `av_find_program_from_stream()`: find the first program containing
/// stream `s`, starting after the program index `last` (C pointer identity
/// is modelled by the index).
#[must_use]
pub fn av_find_program_from_stream(
    ic: &AVFormatContext,
    last: Option<usize>,
    s: i32,
) -> Option<usize> {
    let mut last = last;
    for (i, program) in ic.programs.iter().enumerate() {
        if Some(i) == last {
            last = None;
        } else if last.is_none() && program.stream_index.iter().any(|&idx| idx as i32 == s) {
            return Some(i);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Stream selection
// ---------------------------------------------------------------------------

/// `av_find_default_stream_index()`: pick the stream with the best score.
#[must_use]
pub fn av_find_default_stream_index(s: &AVFormatContext) -> i32 {
    let mut best_stream: i32 = 0;
    let mut best_score: i32 = i32::MIN;

    if s.streams.is_empty() {
        return -1;
    }
    for (i, st) in s.streams.iter().enumerate() {
        let mut score: i32 = 0;
        if st.codecpar.codec_type == media_type::VIDEO {
            if st.disposition & disposition::ATTACHED_PIC != 0 {
                score -= 400;
            }
            if st.codecpar.width != 0 && st.codecpar.height != 0 {
                score += 50;
            }
            score += 25;
        }
        if st.codecpar.codec_type == media_type::AUDIO && st.codecpar.sample_rate != 0 {
            score += 50;
        }
        if st.codec_info_nb_frames != 0 {
            score += 12;
        }
        if st.discard != discard::ALL {
            score += 200;
        }

        if score > best_score {
            best_score = score;
            best_stream = i as i32;
        }
    }
    best_stream
}

/// `av_find_best_stream()`: find the "best" stream of `media_type`.
///
/// Models the upstream call with `decoder_ret == NULL` (see the module
/// docs): `related_stream` restricts the search to that stream's program
/// when `wanted_stream_nb` is negative.
#[must_use]
pub fn av_find_best_stream(
    ic: &AVFormatContext,
    media_type: i32,
    wanted_stream_nb: i32,
    related_stream: i32,
) -> i32 {
    let mut nb_streams = ic.streams.len();
    let mut ret = AVERROR_STREAM_NOT_FOUND;
    let mut best_count: i32 = -1;
    let mut best_multiframe: i32 = -1;
    let mut best_disposition: i32 = -1;
    let mut best_bitrate: i64 = -1;
    let mut program: Option<usize> = None;

    if related_stream >= 0 && wanted_stream_nb < 0 {
        if let Some(pi) = av_find_program_from_stream(ic, None, related_stream) {
            program = Some(pi);
            nb_streams = ic.programs[pi].stream_index.len();
        }
    }

    let mut i = 0usize;
    while i < nb_streams {
        let real_stream_index = match program {
            Some(pi) => ic.programs[pi].stream_index[i] as usize,
            None => i,
        };
        let st = &ic.streams[real_stream_index];
        let par = &st.codecpar;
        let desc = avcodec_descriptor_get(par.codec_id);

        let mut skip = false;
        if par.codec_type != media_type {
            skip = true;
        }
        if !skip {
            if let Some(desc) = desc {
                if desc.props & AV_CODEC_PROP_ENHANCEMENT != 0 {
                    skip = true;
                }
            }
        }
        if !skip && wanted_stream_nb >= 0 && real_stream_index as i32 != wanted_stream_nb {
            skip = true;
        }
        if !skip
            && media_type == media_type::AUDIO
            && (par.ch_layout.nb_channels == 0 || par.sample_rate == 0)
        {
            skip = true;
        }

        if !skip {
            let disposition = i32::from(
                st.disposition & (disposition::HEARING_IMPAIRED | disposition::VISUAL_IMPAIRED)
                    == 0,
            ) + i32::from(st.disposition & disposition::DEFAULT != 0);
            let count = st.codec_info_nb_frames;
            let bitrate = par.bit_rate;
            let multiframe = count.min(5);

            let worse = best_disposition > disposition
                || (best_disposition == disposition && best_multiframe > multiframe)
                || (best_disposition == disposition
                    && best_multiframe == multiframe
                    && best_bitrate > bitrate)
                || (best_disposition == disposition
                    && best_multiframe == multiframe
                    && best_bitrate == bitrate
                    && best_count >= count);

            if !worse {
                best_disposition = disposition;
                best_count = count;
                best_bitrate = bitrate;
                best_multiframe = multiframe;
                ret = real_stream_index as i32;

                // Upstream checks `ret < 0` here, but `ret` was just
                // assigned a non-negative index, so the restart is
                // unreachable. Kept literally.
                if program.is_some() && i == nb_streams - 1 && ret < 0 {
                    program = None;
                    nb_streams = ic.streams.len();
                    i = 0;
                }
            }
        }

        i += 1;
    }

    ret
}

// ---------------------------------------------------------------------------
// Stream specifiers
// ---------------------------------------------------------------------------

/// C `strtol(s, &endptr, 0)` over `bytes` at `pos`.
///
/// Returns `(value, end_pos)`. A 64-bit `long` is modelled (see the module
/// docs); out-of-range values saturate like `strtol` with `ERANGE`.
fn strtol(bytes: &[u8], pos: usize) -> (i64, usize) {
    let mut i = pos;
    // isspace() in the C locale
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }

    // base 0: 0x/0X prefix -> 16, leading 0 -> 8, else 10
    let mut base: u32 = 10;
    if i < bytes.len() && bytes[i] == b'0' {
        if i + 2 < bytes.len()
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes[i + 2].is_ascii_hexdigit()
        {
            base = 16;
            i += 2;
        } else {
            base = 8;
        }
    }

    let mut value: i128 = 0;
    let mut any = false;
    while i < bytes.len() {
        let d = match bytes[i] {
            c @ b'0'..=b'9' => u32::from(c - b'0'),
            c @ b'a'..=b'z' => u32::from(c - b'a') + 10,
            c @ b'A'..=b'Z' => u32::from(c - b'A') + 10,
            _ => break,
        };
        if d >= base {
            break;
        }
        value = value * i128::from(base) + i128::from(d);
        if value > i128::from(i64::MAX) + 1 {
            value = i128::from(i64::MAX) + 1;
        }
        any = true;
        i += 1;
    }

    if !any {
        // No conversion: endptr is the original pointer.
        return (0, pos);
    }

    let value = if negative {
        (-value).max(i128::from(i64::MIN)) as i64
    } else {
        value.min(i128::from(i64::MAX)) as i64
    };
    (value, i)
}

/// Parse a number at `pos` the way `strtol(spec, &endptr, 0)` followed by the
/// delimiter check does in `match_stream_specifier()`.
///
/// Returns the new position or `Err(AVERROR(EINVAL))`.
fn parse_spec_number(bytes: &[u8], pos: usize) -> Result<(i64, usize), i32> {
    let (value, end) = strtol(bytes, pos);
    if end == pos || (end < bytes.len() && bytes[end] != 0 && bytes[end] != b':') {
        return Err(averror(EINVAL));
    }
    let next = if end < bytes.len() && bytes[end] == b':' {
        end + 1
    } else {
        end
    };
    Ok((value, next))
}

/// `match_stream_specifier()`: match `st` against one stream specifier.
///
/// Returns 1 on match, 0 on mismatch, or a negative AVERROR on a malformed
/// specifier. `indexptr` receives the byte position of a trailing index,
/// `g`/`p` receive the matched stream group / program index.
fn match_stream_specifier(
    s: &AVFormatContext,
    st: &AVStream,
    spec: &str,
    mut indexptr: Option<&mut Option<usize>>,
    mut g: Option<&mut Option<usize>>,
    mut p: Option<&mut Option<usize>>,
) -> i32 {
    let bytes = spec.as_bytes();
    let mut match_ = true;
    let mut pos = 0usize;

    while pos < bytes.len() && bytes[pos] != 0 {
        let c = bytes[pos];
        if c.is_ascii_digit() {
            // opt:index
            if let Some(slot) = indexptr.as_deref_mut() {
                *slot = Some(pos);
            }
            return i32::from(match_);
        } else if matches!(c, b'v' | b'a' | b's' | b'd' | b't' | b'V') {
            // opt:[vasdtV]
            let mut nopic = false;
            let type_ = match c {
                b'v' => media_type::VIDEO,
                b'a' => media_type::AUDIO,
                b's' => media_type::SUBTITLE,
                b'd' => media_type::DATA,
                b't' => media_type::ATTACHMENT,
                b'V' => {
                    nopic = true;
                    media_type::VIDEO
                }
                _ => unreachable!(),
            };
            pos += 1;
            if pos < bytes.len() && bytes[pos] != 0 {
                if bytes[pos] != b':' {
                    return averror(EINVAL);
                }
                pos += 1;
            }

            if type_ != st.codecpar.codec_type {
                match_ = false;
            }
            if nopic && st.disposition & disposition::ATTACHED_PIC != 0 {
                match_ = false;
            }
        } else if c == b'g' && bytes.get(pos + 1) == Some(&b':') {
            let mut group_idx: i64 = -1;
            let mut group_id: i64 = -1;
            let mut found = false;
            pos += 2;
            if bytes.get(pos) == Some(&b'#')
                || (bytes.get(pos) == Some(&b'i') && bytes.get(pos + 1) == Some(&b':'))
            {
                pos += 1 + usize::from(bytes[pos] == b'i');
                match parse_spec_number(bytes, pos) {
                    Ok((id, next)) => {
                        group_id = id;
                        pos = next;
                    }
                    Err(e) => return e,
                }
            } else {
                match parse_spec_number(bytes, pos) {
                    Ok((idx, next)) => {
                        group_idx = idx;
                        pos = next;
                    }
                    Err(e) => return e,
                }
            }
            if match_ {
                if group_id > 0 {
                    for (i, group) in s.stream_groups.iter().enumerate() {
                        if group.id == group_id {
                            group_idx = i as i64;
                            break;
                        }
                    }
                }
                if group_idx < 0 || group_idx >= s.stream_groups.len() as i64 {
                    return averror(EINVAL);
                }
                let group = &s.stream_groups[group_idx as usize];
                for entry in &group.entries {
                    if let AVStreamGroupEntry::Stream(idx) = entry {
                        if st.index == s.streams[*idx as usize].index {
                            found = true;
                            if let Some(g_slot) = g.as_deref_mut() {
                                *g_slot = Some(group_idx as usize);
                            }
                            break;
                        }
                    }
                }
            }
            if !found {
                match_ = false;
            }
        } else if c == b'p' && bytes.get(pos + 1) == Some(&b':') {
            let mut found = false;
            pos += 2;
            let prog_id = match parse_spec_number(bytes, pos) {
                Ok((id, next)) => {
                    pos = next;
                    id as i32
                }
                Err(e) => return e,
            };
            if match_ {
                for (i, program) in s.programs.iter().enumerate() {
                    if program.id != prog_id {
                        continue;
                    }
                    for &stream_idx in &program.stream_index {
                        if st.index == s.streams[stream_idx as usize].index {
                            found = true;
                            if let Some(p_slot) = p.as_deref_mut() {
                                *p_slot = Some(i);
                            }
                            break;
                        }
                    }
                    if found {
                        break;
                    }
                }
            }
            if !found {
                match_ = false;
            }
        } else if c == b'#' || (c == b'i' && bytes.get(pos + 1) == Some(&b':')) {
            // opt:stream_id
            pos += 1 + usize::from(c == b'i');
            let (stream_id, end) = strtol(bytes, pos);
            if end == pos || (end < bytes.len() && bytes[end] != 0) {
                return averror(EINVAL);
            }
            return i32::from(match_ && stream_id as i32 == st.id);
        } else if c == b'm' && bytes.get(pos + 1) == Some(&b':') {
            // opt:key[:value]
            if !match_ {
                return 0;
            }
            pos += 2;
            // strchr(spec, ':'): stop at the C string terminator.
            let key_end = bytes[pos..]
                .iter()
                .take_while(|&&b| b != 0)
                .position(|&b| b == b':')
                .map(|off| pos + off);
            let key = match key_end {
                Some(end) => &spec[pos..end],
                None => {
                    let end = bytes[pos..]
                        .iter()
                        .position(|&b| b == 0)
                        .map_or(bytes.len(), |off| pos + off);
                    &spec[pos..end]
                }
            };
            let tag = metadata_get(&st.metadata, key);
            let ret = match tag {
                Some(value) => match key_end {
                    Some(end) => {
                        // strcmp(tag->value, val + 1): the C string ends at NUL.
                        let rest = &spec[end + 1..];
                        let rest = &rest[..rest.find('\0').unwrap_or(rest.len())];
                        value == rest
                    }
                    None => true,
                },
                None => false,
            };
            return i32::from(ret);
        } else if c == b'u' && (pos + 1 >= bytes.len() || bytes[pos + 1] == 0) {
            let par = &st.codecpar;
            let val: i32;
            match par.codec_type {
                media_type::AUDIO => {
                    val = i32::from(par.sample_rate != 0 && par.ch_layout.nb_channels != 0);
                    if par.format == AV_SAMPLE_FMT_NONE {
                        return 0;
                    }
                }
                media_type::VIDEO => {
                    val = i32::from(par.width != 0 && par.height != 0);
                    if par.format == AV_PIX_FMT_NONE {
                        return 0;
                    }
                }
                media_type::UNKNOWN => val = 0,
                _ => val = 1,
            }
            return i32::from(match_ && par.codec_id != AV_CODEC_ID_NONE && val != 0);
        } else {
            return averror(EINVAL);
        }
    }

    i32::from(match_)
}

/// `av_dict_get(metadata, key, NULL, 0)` on the `Vec<(String, String)>`
/// stand-in: case-insensitive, exact key (no `AV_DICT_IGNORE_SUFFIX`).
fn metadata_get<'a>(metadata: &'a [(String, String)], key: &str) -> Option<&'a String> {
    metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v)
}

/// `avformat_match_stream_specifier()`: match a stream against a full
/// stream specifier (e.g. `v`, `a:1`, `#0x12`, `p:2`, `m:language:eng`).
///
/// Returns 1 on match, 0 on mismatch, or a negative AVERROR on an invalid
/// specifier (an error is also logged, as upstream).
pub fn avformat_match_stream_specifier(s: &AVFormatContext, st: &AVStream, spec: &str) -> i32 {
    let mut indexptr: Option<usize> = None;
    let mut g: Option<usize> = None;
    let mut p: Option<usize> = None;
    let mut ret =
        match_stream_specifier(s, st, spec, Some(&mut indexptr), Some(&mut g), Some(&mut p));
    if ret < 0 {
        return match_stream_specifier_error(ret, spec);
    }

    let Some(index_pos) = indexptr else {
        return ret;
    };

    let bytes = spec.as_bytes();
    let (index, end) = strtol(bytes, index_pos);
    if end < bytes.len() && bytes[end] != 0 {
        return match_stream_specifier_error(averror(EINVAL), spec);
    }
    let mut index = index as i32;

    // Not really needed, but saves a loop for simple index specifiers.
    if index_pos == 0 {
        return i32::from(index == st.index);
    }

    let nb_streams = if let Some(gi) = g {
        s.stream_groups[gi].entries.len()
    } else if let Some(pi) = p {
        s.programs[pi].stream_index.len()
    } else {
        s.streams.len()
    };
    let mut i = 0usize;
    while i < nb_streams && index >= 0 {
        if let Some(gi) = g {
            if s.stream_groups[gi].entries[i].type_() != stream_group_entry_type::STREAM {
                i += 1;
                continue;
            }
        }
        let idx = if let Some(gi) = g {
            match s.stream_groups[gi].entries[i] {
                AVStreamGroupEntry::Stream(idx) => idx as usize,
                AVStreamGroupEntry::StreamGroup(_) => unreachable!(),
            }
        } else if let Some(pi) = p {
            s.programs[pi].stream_index[i] as usize
        } else {
            i
        };
        let candidate = &s.streams[idx];
        ret = match_stream_specifier(s, candidate, spec, None, None, None);
        if ret < 0 {
            return match_stream_specifier_error(ret, spec);
        }
        if ret > 0 {
            let was_zero = index == 0;
            index -= 1;
            if was_zero && st.index == candidate.index {
                return 1;
            }
        }
        i += 1;
    }
    0
}

/// The C `error:` label: log invalid specifiers, pass other codes through.
fn match_stream_specifier_error(ret: i32, spec: &str) -> i32 {
    if ret == averror(EINVAL) {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Invalid stream specifier: {spec}.\n"),
        );
    }
    ret
}

// ---------------------------------------------------------------------------
// Frame rate / aspect ratio / time base
// ---------------------------------------------------------------------------

/// `av_guess_sample_aspect_ratio()`: pick the stream SAR when valid, else
/// the frame SAR (the frame's `sample_aspect_ratio`, or the codecpar SAR
/// when no frame is given).
///
/// The `AVFormatContext *format` argument is unused upstream and omitted.
#[must_use]
pub fn av_guess_sample_aspect_ratio(
    stream: Option<&AVStream>,
    frame_sar: Option<AVRational>,
) -> AVRational {
    let undef = AVRational::new(0, 1);
    let mut stream_sar = stream.map_or(undef, |st| st.sample_aspect_ratio);
    let codec_sar = stream.map_or(undef, |st| st.codecpar.sample_aspect_ratio);
    let mut frame_sar = frame_sar.unwrap_or(codec_sar);

    let (num, den, _) = av_reduce(
        i64::from(stream_sar.num),
        i64::from(stream_sar.den),
        i64::from(i32::MAX),
    );
    stream_sar = AVRational::new(num, den);
    if stream_sar.num <= 0 || stream_sar.den <= 0 {
        stream_sar = undef;
    }

    let (num, den, _) = av_reduce(
        i64::from(frame_sar.num),
        i64::from(frame_sar.den),
        i64::from(i32::MAX),
    );
    frame_sar = AVRational::new(num, den);
    if frame_sar.num <= 0 || frame_sar.den <= 0 {
        frame_sar = undef;
    }

    if stream_sar.num != 0 {
        stream_sar
    } else {
        frame_sar
    }
}

/// `av_guess_frame_rate()`: the frame rate to use for `st`.
///
/// The `AVFormatContext *format` and `AVFrame *frame` arguments are unused
/// upstream and omitted; `FFStream.avctx->framerate` is
/// [`AVStream::codec_framerate`].
#[must_use]
pub fn av_guess_frame_rate(st: &AVStream) -> AVRational {
    let mut fr = st.r_frame_rate;
    let desc = avcodec_descriptor_get(st.codecpar.codec_id);
    let avg_fr = st.avg_frame_rate;

    if avg_fr.num > 0
        && avg_fr.den > 0
        && fr.num > 0
        && fr.den > 0
        && avg_fr.q2d() < 70.0
        && fr.q2d() > 210.0
    {
        fr = avg_fr;
    }

    if let Some(desc) = desc {
        if desc.props & AV_CODEC_PROP_FIELDS != 0 {
            let codec_fr = st.codec_framerate;
            if codec_fr.num > 0
                && codec_fr.den > 0
                && (fr.num == 0
                    || (codec_fr.q2d() < fr.q2d() * 0.7
                        && (1.0 - rustmpeg_util::av_div_q(avg_fr, fr).q2d()).abs() > 0.1))
            {
                fr = codec_fr;
            }
        }
    }

    fr
}

/// `avpriv_set_pts_info()`: set the stream time base (reduced) and the PTS
/// wrap bits. Invalid time bases are ignored with an error log.
pub fn avpriv_set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, pts_num: u32, pts_den: u32) {
    let (num, den, exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    let new_tb = AVRational::new(num, den);
    if exact != 0 {
        if new_tb.num != pts_num as i32 && new_tb.num != 0 {
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!(
                    "st:{} removing common factor {} from timebase\n",
                    st.index,
                    pts_num / new_tb.num as u32
                ),
            );
        }
    } else {
        av_log(
            None,
            AV_LOG_WARNING,
            &format!("st:{} has too large timebase, reducing\n", st.index),
        );
    }

    if new_tb.num <= 0 || new_tb.den <= 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Ignoring attempt to set invalid timebase {}/{} for st:{}\n",
                new_tb.num, new_tb.den, st.index
            ),
        );
        return;
    }
    st.time_base = new_tb;
    st.pts_wrap_bits = pts_wrap_bits;
}

// ---------------------------------------------------------------------------
// Misc helpers
// ---------------------------------------------------------------------------

/// `ff_copy_whiteblacklists()`: copy the protocol/codec/format whitelists and
/// the recursion limit from `src` to `dst` (which must not have any yet).
///
/// Returns 0 or `AVERROR(INVALIDDATA)` when the recursion limit is exhausted.
pub fn ff_copy_whiteblacklists(dst: &mut AVFormatContext, src: &AVFormatContext) -> i32 {
    assert!(
        dst.codec_whitelist.is_none()
            && dst.format_whitelist.is_none()
            && dst.protocol_whitelist.is_none()
            && dst.protocol_blacklist.is_none()
    );

    dst.codec_whitelist = src.codec_whitelist.clone();
    dst.format_whitelist = src.format_whitelist.clone();
    dst.protocol_whitelist = src.protocol_whitelist.clone();
    dst.protocol_blacklist = src.protocol_blacklist.clone();

    if src.recursion_limit <= 0 {
        av_log(None, AV_LOG_ERROR, "Too deep recursion\n");
        return AVERROR_INVALIDDATA;
    }
    dst.recursion_limit = src.recursion_limit - 1;
    0
}

/// `ff_is_intra_only()`: whether a codec is intra-only (unknown codecs and
/// non audio/video codecs count as intra-only).
#[must_use]
pub fn ff_is_intra_only(id: i32) -> i32 {
    let Some(d) = avcodec_descriptor_get(id) else {
        return 0;
    };
    if (d.media_type == media_type::VIDEO || d.media_type == media_type::AUDIO)
        && d.props & AV_CODEC_PROP_INTRA_ONLY == 0
    {
        return 0;
    }
    1
}

/// `ff_format_set_url()`: set the context URL (C asserts it is non-NULL and
/// takes ownership of the string).
pub fn ff_format_set_url(s: &mut AVFormatContext, url: String) {
    s.url = url;
}
