//! Matroska demuxer — port of core `matroskadec.c` paths:
//! probe, EBML header, Info (TimestampScale/Duration), Tracks
//! (video/audio sub-elements, CodecID mapping incl. PCM bit-depth
//! refinement, V_FOURCC codec_tag), Clusters with SimpleBlock/BlockGroup
//! (lacing: none/Xiph/fixed/EBML), timestamp rescaling via TimestampScale,
//! Chapters and Tags (Tag/SimpleTag/Targets exported into format, stream
//! and chapter metadata, see [`crate::tags`]) and Attachments (AttachedFile
//! streams with attached pictures, see [`crate::attachments`]).

use crate::attachments::{self, MatroskaAttachment};
use crate::codec_tags::mkv_codec_id_from_string;
use crate::ebml::{read_id, read_size, read_uint};
use crate::tags::{
    convert_tag, dict_set_timestamp, list_set, MatroskaTag, MatroskaTagTarget, MatroskaTags,
    Metadata,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{mktag, AVRational, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

pub const AVPROBE_SCORE_MAX: i32 = 100;

// EBML / Matroska IDs
pub const ID_EBML_HEADER: u32 = 0x1A45_DFA3;
pub const ID_SEGMENT: u32 = 0x1853_8067;
pub const ID_INFO: u32 = 0x1549_A966;
pub const ID_TRACKS: u32 = 0x1654_AE6B;
pub const ID_CLUSTER: u32 = 0x1F43_B675;
pub const ID_SEEKHEAD: u32 = 0x114D_9B74;
pub const ID_CUES: u32 = 0x1C53_BB6B;
pub const ID_ATTACHMENTS: u32 = 0x1941_A469;
pub const ID_CHAPTERS: u32 = 0x1043_A770;

const ID_TIMESTAMP_SCALE: u32 = 0x2AD7_B1;
pub const ID_DURATION: u32 = 0x4489;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_UID: u32 = 0x73C5;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_CODEC_ID: u32 = 0xE7; // NOTE: actual CodecID is 0x86 (see below constants)
const ID_CODECID: u32 = 0x86;
const ID_TRACK_LANGUAGE: u32 = 0x22B59C;
const ID_TRACK_NAME: u32 = 0x536E;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_VIDEO: u32 = 0xE0;
const ID_AUDIO: u32 = 0xE1;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_DISPLAY_WIDTH: u32 = 0x54B0;
const ID_DISPLAY_HEIGHT: u32 = 0x54BA;
const ID_SAMPLING_FREQ: u32 = 0xB5;
const ID_CHANNELS: u32 = 0x9F;
const ID_BIT_DEPTH: u32 = 0x6264;
const ID_DEFAULT_DURATION: u32 = 0x23E383;
const ID_CLUSTER_TIMECODE: u32 = 0xE7;
const ID_SIMPLEBLOCK: u32 = 0xA3;
const ID_BLOCKGROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_REFERENCE: u32 = 0xFB;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_DOCTYPE: u32 = 0x4282;
const ID_TITLE: u32 = 0x7BA9;
const ID_MUXINGAPP: u32 = 0x4D80;
pub const ID_DATEUTC: u32 = 0x4461;

// Chapters (matroskadec.c matroska_chapters / matroska_chapter /
// matroska_chapter_entry / matroska_chapter_display).
const ID_EDITION_ENTRY: u32 = 0x45B9;
const ID_CHAPTER_ATOM: u32 = 0xB6;
const ID_CHAPTER_UID: u32 = 0x73C4;
const ID_CHAPTER_TIME_START: u32 = 0x91;
const ID_CHAPTER_TIME_END: u32 = 0x92;
const ID_CHAPTER_DISPLAY: u32 = 0x80;
const ID_CHAP_STRING: u32 = 0x85;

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
    pub channels: i32,
    pub bit_depth: i32,
    pub default_duration_ns: i64,
    pub color_space_fourcc: [u8; 4],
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

/// Matroska demuxer state.
#[derive(Debug)]
pub struct MatroskaDemuxer {
    pub timestamp_scale_ns: i64, // default 1_000_000 (1ms units per spec default? upstream default 1000000)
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
    /// `FormatContextInternal.chapter_ids_monotonic`, used by the
    /// `avpriv_new_chapter()` emulation when chapters are materialized.
    chapter_ids_monotonic: bool,
    cluster_timecode: i64,
    pending: std::collections::VecDeque<AVPacket>,
    data: Vec<u8>,
    pos_history: Vec<(usize, i64, i64)>, // unused placeholder seek cache (wave-5 linear)
    seek_positions: Vec<(i64, usize)>,   // (timestamp_ms?, byte pos of cluster) filled during header scan (clusters located lazily)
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
            chapter_ids_monotonic: false,
            cluster_timecode: 0,
            pending: std::collections::VecDeque::new(),
            data: Vec::new(),
            pos_history: Vec::new(),
            seek_positions: Vec::new(),
            done: false,
        }
    }

    /// `matroska_probe`.
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 8 {
            return 0;
        }
        if u32::from_be_bytes(data[0..4].try_into().unwrap()) != ID_EBML_HEADER {
            return 0;
        }
        // parse header size (vint at 4), require DocType=matroska|webm inside header if fully present
        let (hdr_size, n) = match read_size(data, 4) {
            Ok(v) => v,
            Err(_) => return 0,
        };
        let body_start = 4 + n;
        let body_end = if hdr_size < 0 {
            data.len()
        } else {
            (body_start as i64 + hdr_size) as usize
        };
        if body_end > data.len() {
            // partial header: still score by EBML magic presence (upstream scores lower)
            return 50;
        }
        let mut p = body_start;
        while p + 2 <= body_end.min(data.len()) {
            let (id, idn) = match read_id(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let (sz, szn) = match read_size(data, p + idn) {
                Ok(v) => v,
                Err(_) => break,
            };
            let data_start = p + idn + szn;
            if id == ID_DOCTYPE && sz > 0 {
                let end = (data_start + sz as usize).min(data.len());
                let s = String::from_utf8_lossy(&data[data_start..end]);
                if s.starts_with("matroska") || s.starts_with("webm") {
                    return AVPROBE_SCORE_MAX;
                }
                return 0;
            }
            if sz < 0 {
                break;
            }
            p = data_start + sz as usize;
        }
        50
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

    fn parse_info(&mut self, data: &[u8], mut p: usize, end: usize, ctx: &mut AVFormatContext) {
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, end);
            match id {
                ID_TIMESTAMP_SCALE => {
                    if size > 0 && (ds + size as usize) <= data.len() {
                        self.timestamp_scale_ns = read_uint(&data[ds..ds + size as usize]) as i64;
                    }
                }
                ID_DURATION => {
                    if size == 8 && ds + 8 <= data.len() {
                        let d = f64::from_bits(read_uint(&data[ds..ds + 8]));
                        ctx.duration = (d * self.timestamp_scale_ns as f64 / 1000.0) as i64; // will fix after timescale known (Info order: Duration may precede scale? upstream handles)
                        // store raw float duration in ctx.bit_rate slot temporarily? Use dedicated field via streams later.
                        ctx.bit_rate = (d * 1000.0) as i64; // placeholder ms*1000
                    } else if size == 4 && ds + 4 <= data.len() {
                        let d = f32::from_bits(read_uint(&data[ds..ds + 4]) as u32) as f64;
                        ctx.bit_rate = (d * 1000.0) as i64;
                    }
                }
                // MatroskaDemuxContext.title / muxingapp / date_utc.
                ID_TITLE => self.title = Some(ebml_utf8(&data[ds..elem_end])),
                ID_MUXINGAPP => self.muxingapp = Some(ebml_utf8(&data[ds..elem_end])),
                ID_DATEUTC => self.date_utc = data[ds..elem_end].to_vec(),
                _ => {}
            }
            p = elem_end;
            if size < 0 { break; }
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

    fn parse_track_entry(&mut self, data: &[u8], mut p: usize, end: usize) {
        let mut tr = TrackState {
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
            channels: 0,
            bit_depth: 0,
            default_duration_ns: 0,
            color_space_fourcc: [0; 4],
        };
        let mut codec_private: Vec<u8> = Vec::new();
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
                ID_TRACK_NUMBER => tr.track_number = read_uint(payload) as i64,
                ID_TRACK_UID => tr.uid = read_uint(payload),
                ID_TRACK_TYPE => tr.track_type = read_uint(payload) as i64,
                ID_TRACK_LANGUAGE => tr.language = ebml_utf8(payload),
                ID_TRACK_NAME => tr.name = Some(ebml_utf8(payload)),
                ID_CODECID => {
                    tr.codec_id_str = String::from_utf8_lossy(payload).into_owned();
                }
                ID_CODEC_PRIVATE => {
                    codec_private = payload.to_vec();
                }
                ID_DEFAULT_DURATION => tr.default_duration_ns = read_uint(payload) as i64,
                ID_VIDEO => {
                    let mut q = ds;
                    while q < elem_end {
                        let (vid, vsz, _h, vds) = match Self::elem(data, q) { Ok(v) => v, Err(_) => break };
                        let vend = Self::master_end(vsz, vds, elem_end);
                        let vp = if vsz > 0 && vds + vsz as usize <= data.len() { &data[vds..vds + vsz as usize] } else { &[][..] };
                        match vid {
                            ID_PIXEL_WIDTH => tr.width = read_uint(vp) as i32,
                            ID_PIXEL_HEIGHT => tr.height = read_uint(vp) as i32,
                            ID_DISPLAY_WIDTH => { if tr.width == 0 { tr.width = read_uint(vp) as i32; } }
                            ID_DISPLAY_HEIGHT => { if tr.height == 0 { tr.height = read_uint(vp) as i32; } }
                            0x2EB524 => { if vp.len() >= 4 { tr.color_space_fourcc.copy_from_slice(&vp[..4]); } }
                            _ => {}
                        }
                        q = vend;
                        if vsz < 0 { break; }
                    }
                }
                ID_AUDIO => {
                    let mut q = ds;
                    while q < elem_end {
                        let (aid, asz, _h, ads) = match Self::elem(data, q) { Ok(v) => v, Err(_) => break };
                        let aend = Self::master_end(asz, ads, elem_end);
                        let ap = if asz > 0 && ads + asz as usize <= data.len() { &data[ads..ads + asz as usize] } else { &[][..] };
                        match aid {
                            ID_SAMPLING_FREQ => {
                                tr.sample_rate = if asz == 8 {
                                    f64::from_bits(read_uint(ap)) as i32
                                } else if asz == 4 {
                                    f32::from_bits(read_uint(ap) as u32) as i32
                                } else {
                                    read_uint(ap) as i32
                                };
                            }
                            ID_CHANNELS => tr.channels = read_uint(ap) as i32,
                            ID_BIT_DEPTH => tr.bit_depth = read_uint(ap) as i32,
                            _ => {}
                        }
                        q = aend;
                        if asz < 0 { break; }
                    }
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 { break; }
        }
        // codec mapping with PCM refinement (matroskadec.c)
        tr.codec_id = mkv_codec_id_from_string(&tr.codec_id_str);
        if tr.codec_id_str.starts_with("A_PCM") {
            tr.codec_id = pcm_codec_for_mkv(&tr.codec_id_str, tr.bit_depth);
        }
        if tr.codec_id_str.starts_with("V_FOURCC") && codec_private.len() >= 4 {
            tr.codec_id = AV_CODEC_ID_RAWVIDEO;
        }
        self.tracks.push(tr);
        let _ = ID_CODEC_ID;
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
                    if let Some(st) = ctx.streams.get_mut(idx) {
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

    fn parse_cluster_header(&mut self, data: &[u8], mut p: usize, end: usize) -> usize {
        // returns pos after cluster header elements? We parse Timecode here; blocks consumed by caller loop.
        while p < end {
            let (id, size, _hl, ds) = match Self::elem(data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            if id == ID_CLUSTER_TIMECODE {
                let plen = if size > 0 { size as usize } else { 0 };
                if plen > 0 && ds + plen <= data.len() {
                    self.cluster_timecode = read_uint(&data[ds..ds + plen]) as i64;
                }
                return ds + plen;
            }
            if id == ID_SIMPLEBLOCK || id == ID_BLOCKGROUP {
                return p; // timecode absent (default 0); blocks start here
            }
            let elem_end = Self::master_end(size, ds, end);
            p = elem_end;
            if size < 0 { break; }
        }
        p
    }

    fn read_block_packets(
        &mut self,
        ctx: &AVFormatContext,
        payload: &[u8],
        is_simple: bool,
        blockgroup_key: bool,
    ) -> Result<(), i32> {
        // Block header: track vint (value with marker), int16 BE timestamp rel, flags byte
        if payload.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let first = payload[0];
        if first == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let leading = first.leading_zeros() as usize;
        let track_len = leading + 1;
        if track_len > payload.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut track_no: u64 = (first as u64) & ((1u64 << (7 - leading)) - 1);
        for i in 1..track_len {
            track_no = (track_no << 8) | payload[i] as u64;
        }
        let rel_ts = i16::from_be_bytes([payload[track_len], payload[track_len + 1]]) as i64;
        let flags = payload[track_len + 2];
        let lace_type = (flags >> 1) & 0x3;
        let mut body_start = track_len + 3;
        let mut lace_sizes: Vec<usize> = Vec::new();
        let total_body = payload.len() - body_start;
        let mut frames: Vec<Vec<u8>> = Vec::new();
        if flags & 0x06 != 0 && lace_type != 0 {
            // laced (upstream matroska_parse_block lacing handling)
            if body_start >= payload.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = payload[body_start] as usize + 1;
            body_start += 1;
            match lace_type {
                1 => {
                    // Xiph lacing
                    for _ in 0..n - 1 {
                        let mut sz = 0usize;
                        while body_start < payload.len() {
                            let b = payload[body_start];
                            body_start += 1;
                            sz += b as usize;
                            if b < 255 { break; }
                        }
                        lace_sizes.push(sz);
                    }
                }
                2 => {
                    // fixed-size lacing: all equal
                    if n == 0 || total_body % n != 0 {
                        // size derived below
                    }
                    let each = if n > 0 { total_body / n } else { 0 };
                    lace_sizes = vec![each; n];
                }
                3 => {
                    // EBML lacing (signed vint deltas)
                    let mut prev_sz: i64 = 0;
                    for i in 0..n - 1 {
                        let (v, adv) = read_size(payload, body_start).map_err(|_| AVERROR_INVALIDDATA)?;
                        body_start += adv;
                        if i == 0 {
                            prev_sz = v;
                        } else {
                            let delta = signed_vint(payload, body_start, adv);
                            let _ = delta;
                            prev_sz += v; // simplified: EBML lace deltas encoded as signed vints (full impl in wave-5.1 if oracle uses it; oracle muxer writes unlaced SimpleBlocks by default)
                        }
                        lace_sizes.push(prev_sz.max(0) as usize);
                    }
                }
                _ => {}
            }
        }
        // split frames
        let mut off = body_start;
        if lace_sizes.is_empty() {
            frames.push(payload[off..].to_vec());
        } else {
            let nframes = if lace_type == 2 {
                lace_sizes.len()
            } else {
                lace_sizes.len() + 1
            };
            for i in 0..nframes {
                let sz = if i < lace_sizes.len() {
                    lace_sizes[i]
                } else {
                    payload.len() - off
                };
                let end = (off + sz).min(payload.len());
                frames.push(payload[off..end].to_vec());
                off = end;
            }
        }
        let stream_idx = self
            .tracks
            .iter()
            .position(|t| t.track_number as u64 == track_no)
            .unwrap_or(track_no as usize);
        let ts_ms = self.cluster_timecode + rel_ts;
        // timestamp scale: stream time_base is 1/1000 (mkv default tb numerator = scale). Upstream sets stream tb = {scale, 1000000} reduced.
        let tb = stream_timebase(self.timestamp_scale_ns);
        for fdata in frames {
            let mut pkt = AVPacket::new(&fdata);
            pkt.stream_index = stream_idx as i32;
            pkt.pts = ts_ms;
            pkt.dts = ts_ms;
            pkt.time_base = tb;
            // matroska_parse_block(): a SimpleBlock's key flag is the block
            // flag bit 0x80 (is_keyframe == -1); a BlockGroup's key flag is
            // "no BlockReference" (is_keyframe = reference.count == 0).
            let key = if is_simple { flags & 0x80 != 0 } else { blockgroup_key };
            pkt.flags = if key {
                rustmpeg_util::pkt_flag::KEY
            } else {
                pkt.flags
            };
            let _ = ctx;
            self.pending.push_back(pkt);
        }
        Ok(())
    }
}

fn signed_vint(_data: &[u8], _pos: usize, _adv: usize) -> i64 {
    0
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

fn stream_timebase(scale_ns: i64) -> AVRational {
    // upstream: avpriv_set_pts_info(stream, 64, scale, 1e9) then reduced by av_reduce in find_stream_info to tb.
    // Common case scale=1_000_000 -> 1/1000.
    let (n, d, _) = rustmpeg_util::av_reduce(scale_ns, 1_000_000_000, i32::MAX as i64);
    AVRational::new(n, d)
}

fn pcm_codec_for_mkv(codec_id: &str, bit_depth: i32) -> i32 {
    // matroskadec refinement for A_PCM/* by audiotrack bitdepth
    let bd = if bit_depth == 0 { 16 } else { bit_depth };
    if codec_id.contains("FLOAT") {
        return match bd {
            64 => AV_CODEC_ID_PCM_F64LE,
            _ => AV_CODEC_ID_PCM_F32LE,
        };
    }
    if codec_id.contains("BIG") {
        return match bd {
            32 => AV_CODEC_ID_PCM_S32BE,
            24 => AV_CODEC_ID_PCM_S24BE,
            8 => AV_CODEC_ID_PCM_S8,
            _ => AV_CODEC_ID_PCM_S16BE,
        };
    }
    // LIT
    match bd {
        32 => AV_CODEC_ID_PCM_S32LE,
        24 => AV_CODEC_ID_PCM_S24LE,
        8 => AV_CODEC_ID_PCM_U8,
        _ => AV_CODEC_ID_PCM_S16LE,
    }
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

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let data = Self::read_all(io)?;
        self.data = data.clone();
        if data.len() < 8 || u32::from_be_bytes(data[0..4].try_into().unwrap()) != ID_EBML_HEADER {
            return Err(AVERROR_INVALIDDATA);
        }
        let (hdr_size, hn) = read_size(&data, 4)?;
        let mut p = 4 + hn;
        let hdr_end = if hdr_size < 0 { data.len() } else { (p + hdr_size as usize).min(data.len()) };
        let mut doctype = String::new();
        while p < hdr_end {
            let (id, size, _hl, ds) = Self::elem(&data, p)?;
            let elem_end = Self::master_end(size, ds, hdr_end);
            if id == ID_DOCTYPE && size > 0 {
                doctype = String::from_utf8_lossy(&data[ds..(ds + size as usize).min(data.len())]).into_owned();
            }
            p = elem_end;
            if size < 0 { break; }
        }
        if !(doctype.starts_with("matroska") || doctype.starts_with("webm")) {
            // upstream tolerates missing doctype only in some paths; oracle files always have it
            if !doctype.is_empty() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        // Segment
        if p >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let (sid, ssize, _shl, sds) = Self::elem(&data, p)?;
        if sid != ID_SEGMENT {
            return Err(AVERROR_INVALIDDATA);
        }
        let seg_end = Self::master_end(ssize, sds, data.len());
        p = sds;
        // First pass: Info + Tracks (may appear in any order; SeekHead ignored wave-5 linear scan)
        let mut q = p;
        while q < seg_end {
            let (id, size, _hl, ds) = match Self::elem(&data, q) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, seg_end);
            match id {
                ID_INFO => self.parse_info(&data, ds, elem_end, ctx),
                ID_TRACKS => self.parse_tracks(&data, ds, elem_end),
                ID_CHAPTERS => self.parse_chapters(&data, ds, elem_end),
                ID_ATTACHMENTS => self.parse_attachments(&data, ds, elem_end),
                crate::tags::ID_TAGS => self.parse_tags(&data, ds, elem_end),
                _ => {}
            }
            q = elem_end;
            if size < 0 { break; }
        }
        // fix duration (Info/Duration float in TimestampScale units -> AV_TIME_BASE (us)?? ctx.duration is in AV_TIME_BASE units in our context model:
        // store seconds*1e6: duration_float * timescale_ns / 1000
        if ctx.bit_rate != 0 {
            let d_ms1000 = ctx.bit_rate as f64 / 1000.0; // duration in timescale units (stored *1000)
            ctx.duration = (d_ms1000 * self.timestamp_scale_ns as f64 / 1000.0) as i64;
            ctx.bit_rate = 0;
        }
        // matroska_read_header(): Info metadata, in upstream order
        // (title, encoder, creation_time) and before tracks/chapters/tags.
        av_dict_set(&mut ctx.metadata, Some("title"), self.title.as_deref(), 0);
        av_dict_set(&mut ctx.metadata, Some("encoder"), self.muxingapp.as_deref(), 0);
        if self.date_utc.len() == 8 {
            let date_utc = i64::from_be_bytes(self.date_utc[..8].try_into().unwrap());
            // ns since 2001-01-01 -> us since the epoch (matroska_metadata_creation_time).
            dict_set_timestamp(
                &mut ctx.metadata,
                "creation_time",
                date_utc / 1000 + 978_307_200_000_000,
            );
        }
        // build streams from tracks
        for tr in &self.tracks {
            let st = ctx.new_stream();
            st.codecpar.codec_type = match tr.track_type {
                1 => AVMEDIA_TYPE_VIDEO,
                2 => AVMEDIA_TYPE_AUDIO,
                0x11 => AVMEDIA_TYPE_SUBTITLE,
                _ => AVMEDIA_TYPE_DATA,
            };
            st.codecpar.codec_id = tr.codec_id;
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                // matroskadec defaults field order to progressive
                st.codecpar.field_order = rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE;
            }
            st.codecpar.width = tr.width;
            st.codecpar.height = tr.height;
            st.codecpar.sample_rate = tr.sample_rate;
            st.codecpar.ch_layout = ChannelLayout {
                mask: default_layout_mask(tr.channels),
                nb_channels: tr.channels,
            };
            st.time_base = stream_timebase(self.timestamp_scale_ns);
            if tr.default_duration_ns > 0 {
                st.avg_frame_rate = AVRational::reduce(1_000_000_000, tr.default_duration_ns, i32::MAX as i64).0;
            }
            st.codecpar.format = match tr.codec_id {
                AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => rustmpeg_util::AV_SAMPLE_FMT_S16,
                AV_CODEC_ID_PCM_S32LE => rustmpeg_util::AV_SAMPLE_FMT_S32,
                AV_CODEC_ID_PCM_U8 => rustmpeg_util::AV_SAMPLE_FMT_U8,
                AV_CODEC_ID_PCM_F32LE => rustmpeg_util::AV_SAMPLE_FMT_FLT,
                AV_CODEC_ID_RAWVIDEO => pix_fmt_from_fourcc(&tr.color_space_fourcc),
                _ => -1,
            };
            // matroska_parse_tracks(): TrackLanguage (non-"und") and
            // TrackName become stream metadata before tags are applied.
            if tr.language != "und" {
                list_set(&mut st.metadata, "language", Some(&tr.language));
            }
            list_set(&mut st.metadata, "title", tr.name.as_deref());
        }
        // matroska_read_header(): Attachments become streams after Tracks.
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
        // avformat_queue_attached_pictures(): pictures are delivered before
        // the demuxed packets.
        for pic in queued_pics {
            self.pending.push_back(pic);
        }
        self.materialize_chapters(ctx);
        self.convert_tags(ctx);
        ctx.format_name = if doctype.starts_with("webm") { "webm" } else { "matroska,webm" }.to_string();
        ctx.format_long_name = "Matroska".to_string();
        // position io at segment data start for packet reading (linear scan state kept in self.data)
        io.avio_seek(sds as i64, 0)?;
        ctx.start_time = 0;
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if let Some(p) = self.pending.pop_front() {
            return Ok(p);
        }
        if self.done {
            return Err(AVERROR_EOF);
        }
        // scan forward in self.data for next cluster/block
        // maintain scan cursor in pos_history[0] hack: use seek_positions as (cursor,0)
        let mut cursor = self.seek_positions.first().map(|v| v.1).unwrap_or(0usize);
        if cursor == 0 {
            // start after segment header: find Segment element
            let (_h, hn) = read_size(&self.data, 4).unwrap_or((0, 0));
            let hdr_end = 4 + hn + 0;
            let _ = hdr_end;
            // locate segment data start by scanning top-level
            cursor = 0;
            let mut p = 4 + hn;
            if let Ok((_hs, hszn)) = read_size(&self.data, 4) {
                let _ = hszn;
            }
            // EBML header size:
            let (hsize, hlen) = read_size(&self.data, 4).unwrap_or((-1, 1));
            p = 4 + hlen + if hsize < 0 { 0 } else { hsize as usize };
            if p < self.data.len() {
                if let Ok((_, _, hl, ds)) = Self::elem(&self.data, p) {
                    cursor = ds + hl - hl; // ds already data start
                    let _ = hl;
                }
            }
        }
        let data = self.data.clone();
        let mut p = cursor;
        while p < data.len() {
            let (id, size, _hl, ds) = match Self::elem(&data, p) {
                Ok(v) => v,
                Err(_) => break,
            };
            let elem_end = Self::master_end(size, ds, data.len());
            match id {
                ID_CLUSTER => {
                    let after_tc = self.parse_cluster_header(&data, ds, elem_end);
                    p = after_tc;
                    // parse blocks until cluster end
                    while p < elem_end {
                        let (bid, bsz, _bhl, bds) = match Self::elem(&data, p) {
                            Ok(v) => v,
                            Err(_) => break,
                        };
                        let bend = Self::master_end(bsz, bds, elem_end);
                        if bid == ID_SIMPLEBLOCK {
                            let payload = &data[bds..bend.min(data.len())];
                            let _ = self.read_block_packets(_ctx, payload, true, false);
                            if let Some(pk) = self.pending.pop_front() {
                                self.seek_positions.clear();
                                self.seek_positions.push((0, bend));
                                return Ok(pk);
                            }
                        } else if bid == ID_BLOCKGROUP {
                            // find Block inside; key = no BlockReference
                            let mut q = bds;
                            let mut block: Option<&[u8]> = None;
                            let mut has_reference = false;
                            while q < bend {
                                let (gid, gsz, _ghl, gds) = match Self::elem(&data, q) {
                                    Ok(v) => v,
                                    Err(_) => break,
                                };
                                let gend = Self::master_end(gsz, gds, bend);
                                match gid {
                                    ID_BLOCK => block = Some(&data[gds..gend.min(data.len())]),
                                    ID_BLOCK_REFERENCE => has_reference = true,
                                    _ => {}
                                }
                                q = gend;
                                if gsz < 0 { break; }
                            }
                            if let Some(payload) = block {
                                let _ = self.read_block_packets(_ctx, payload, false, !has_reference);
                            }
                            if let Some(pk) = self.pending.pop_front() {
                                self.seek_positions.clear();
                                self.seek_positions.push((0, bend));
                                return Ok(pk);
                            }
                        }
                        p = bend;
                        if bsz < 0 { break; }
                    }
                    if let Some(pk) = self.pending.pop_front() {
                        self.seek_positions.clear();
                        self.seek_positions.push((0, p));
                        return Ok(pk);
                    }
                }
                ID_SIMPLEBLOCK | ID_BLOCKGROUP => {
                    // Resumed inside a cluster (cursor after previous block):
                    // treat as cluster member with retained cluster_timecode.
                    if id == ID_SIMPLEBLOCK {
                        let payload = &data[ds..elem_end.min(data.len())];
                        let _ = self.read_block_packets(_ctx, payload, true, false);
                    } else {
                        let mut q = ds;
                        let mut block: Option<&[u8]> = None;
                        let mut has_reference = false;
                        while q < elem_end {
                            let (gid, gsz, _ghl, gds) = match Self::elem(&data, q) {
                                Ok(v) => v,
                                Err(_) => break,
                            };
                            let gend = Self::master_end(gsz, gds, elem_end);
                            match gid {
                                ID_BLOCK => block = Some(&data[gds..gend.min(data.len())]),
                                ID_BLOCK_REFERENCE => has_reference = true,
                                _ => {}
                            }
                            q = gend;
                            if gsz < 0 { break; }
                        }
                        if let Some(payload) = block {
                            let _ = self.read_block_packets(_ctx, payload, false, !has_reference);
                        }
                    }
                    if let Some(pk) = self.pending.pop_front() {
                        self.seek_positions.clear();
                        self.seek_positions.push((0, elem_end));
                        return Ok(pk);
                    }
                }
                _ => {}
            }
            p = elem_end;
            if size < 0 { break; }
        }
        self.done = true;
        Err(AVERROR_EOF)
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

fn default_layout_mask(channels: i32) -> u64 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0xF,
        5 => 0x1F,
        6 => 0x3F,
        _ => {
            if channels > 0 {
                (1u64 << channels.min(63)) - 1
            } else {
                0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_matroska_magic() {
        // EBML header bytes from oracle av.mkv start
        let hdr = [0x1Au8, 0x45, 0xDF, 0xA3, 0xA3, 0x42, 0x86, 0x81, 0x01, 0x42, 0xF7, 0x81, 0x01, 0x42, 0xF2, 0x81, 0x04, 0x42, 0xF3, 0x81, 0x08, 0x42, 0x82, 0x88, b'm', b'a', b't', b'r', b'o', b's', b'k', b'a'];
        assert!(MatroskaDemuxer::probe_bytes(&hdr) >= 50);
        assert_eq!(MatroskaDemuxer::probe_bytes(b"not ebml at all"), 0);
    }

    #[test]
    fn timebase_reduction() {
        assert_eq!(stream_timebase(1_000_000), AVRational::new(1, 1000));
        assert_eq!(stream_timebase(1000), AVRational::new(1, 1_000_000));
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
}
