//! Matroska muxer — port of `matroskaenc.c` core layout:
//! EBML header (DocType matroska v4 / read v2), Segment (unknown size),
//! SeekHead placeholder Void, Info (TimestampScale=1000000, MuxingApp),
//! Tracks, Chapters (from `AVFormatContext.chapters`, mkv_write_chapters),
//! Tags (mkv_write_tags: format/stream/chapter metadata as Tag/SimpleTag,
//! with per-track reserved DURATION SimpleTags patched by the trailer and
//! applied in [`finish_buffer`]), Attachments (mkv_write_attachments for
//! `AVMEDIA_TYPE_ATTACHMENT` streams, FileUID = TrackUID, plus the
//! attachment-targeted tags) and the Info DateUTC written from the format
//! `creation_time` metadata, one Cluster per `cluster_size`-ish
//! grouping (we emit one
//! cluster per write_header..trailer session with SimpleBlocks, then
//! patch SeekHead/Cues minimally: Cues written at trailer like upstream
//! default (no live cues), SeekHead entries for Info/Tracks/Chapters/Tags/
//! Cues).
//!
//! Byte layout matches upstream *structure*; exact byte identity with
//! oracle muxer is not claimed (UIDs/timestamps/element sizing differ),
//! but demux-by-oracle compatibility is verified in tests.

use crate::attachments;
use crate::codec_tags::mkv_string_for_codec;
use crate::riff::{
    ff_codec_get_id, ff_codec_get_tag, ff_put_bmp_header, ff_put_wav_header, BMP_TAGS,
    FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX, MOV_VIDEO_TAGS, WAV_TAGS,
};
use crate::demux::{ID_ATTACHMENTS, ID_CHAPTERS, ID_CUES, ID_DATEUTC, ID_DURATION, ID_CLUSTER, ID_EBML_HEADER, ID_INFO, ID_SEGMENT, ID_SEEKHEAD, ID_TRACKS};
use crate::language::{ff_convert_lang_to, AV_LANG_ISO639_2_BIBL};
use crate::tags::{
    list_metadata_conv, metadata_conv, MetadataConv, ID_SIMPLETAG, ID_TAG, ID_TAGLANG, ID_TAGNAME,
    ID_TAGSTRING, ID_TAGS, ID_TAGTARGETS, ID_TAGTARGETS_ATTACHUID, ID_TAGTARGETS_CHAPTERUID,
    ID_TAGTARGETS_TRACKUID, MKV_METADATA_CONV,
};
use crate::ebml::{write_id, write_size_min, write_size_width, write_uint};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::aviobuf::{avio_get_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::context::{disposition, AVFormatContext, OutputFormat};
use rustmpeg_util::error::averror;
use rustmpeg_util::opt::AVDictionary;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVRational, AVPacket};

/// `EINVAL` (matroskaenc error paths).
const EINVAL: i32 = 22;
/// `ENOSYS` (matroskaenc error paths).
const ENOSYS: i32 = 38;

struct ElemWriter {
    buf: Vec<u8>,
}

impl ElemWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn id(&mut self, id: u32) {
        write_id(&mut self.buf, id);
    }
    fn size(&mut self, sz: u64) {
        write_size_min(&mut self.buf, sz);
    }
    fn uint_elem(&mut self, id: u32, v: u64) {
        // minimal width (upstream ebml_put_uint with width from value)
        let w = uint_width(v);
        self.id(id);
        self.size(w as u64);
        write_uint(&mut self.buf, v, w);
    }
    /// `put_ebml_uid()`: a UID always uses a fixed 8-byte payload.
    fn uid_elem(&mut self, id: u32, uid: u64) {
        self.id(id);
        self.size(8);
        write_uint(&mut self.buf, uid, 8);
    }
    fn str_elem(&mut self, id: u32, s: &str) {
        self.id(id);
        self.size(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn bytes_elem(&mut self, id: u32, data: &[u8]) {
        self.id(id);
        self.size(data.len() as u64);
        self.buf.extend_from_slice(data);
    }
    fn float64_elem(&mut self, id: u32, v: f64) {
        self.id(id);
        self.size(8);
        self.buf.extend_from_slice(&v.to_bits().to_be_bytes());
    }
    /// master with known-size placeholder patched after content written:
    /// caller writes content into a sub-writer then wraps.
    fn master(&mut self, id: u32, content: &[u8]) {
        self.id(id);
        self.size(content.len() as u64);
        self.buf.extend_from_slice(content);
    }
}

fn uint_width(mut v: u64) -> usize {
    let mut w = 1;
    while v > 0 {
        w += 1;
        v >>= 8;
    }
    if v == 0 && w > 1 {
        w - 1
    } else {
        (w - 1).max(1)
    }
}

/// `DURATION_STRING_LENGTH`: `HH:MM:SS.nnnnnnnnn` is 18 characters, the
/// written TagString payload also carries the C string's NUL terminator.
const DURATION_STRING_LENGTH: usize = 19;

/// `DURATION_SIMPLETAG_SIZE`: the reserved Void size for the per-track
/// DURATION SimpleTag that the trailer patches in (`2 + 1` SimpleTag
/// id+size, `2 + 1 + 8` TagName "DURATION", `2 + 1 + 19` TagString).
const DURATION_SIMPLETAG_SIZE: usize = 2 + 1 + (2 + 1 + 8) + (2 + 1 + DURATION_STRING_LENGTH);

/// `put_ebml_void()`: reserve `size` bytes as an EBML Void element.
fn put_ebml_void(out: &mut Vec<u8>, size: usize) {
    debug_assert!(size >= 2);
    write_id(out, 0xEC);
    let payload = if size < 10 {
        let payload = size - 2;
        write_size_min(out, payload as u64);
        payload
    } else {
        let payload = size - 9;
        write_size_width(out, payload as u64, 8);
        payload
    };
    out.resize(out.len() + payload, 0);
}

/// `av_dict_get(md, key, NULL, 0)` over the crate's `AVDictionary`.
fn meta_get<'a>(md: &'a Option<AVDictionary>, key: &str) -> Option<&'a str> {
    rustmpeg_util::opt::av_dict_get(md.as_ref(), key, None, 0).and_then(|e| e.value.as_deref())
}

/// `ff_parse_creation_time_metadata(s, &ts, 0)` (libavformat/mux.c): the
/// format-level "creation_time" metadata parsed by `av_parse_time`.
fn creation_time_us(metadata: &Option<AVDictionary>) -> Option<i64> {
    let entry = rustmpeg_util::opt::av_dict_get(metadata.as_ref(), "creation_time", None, 0)?;
    let value = entry.value.as_deref()?;
    let mut timestamp = 0i64;
    if rustmpeg_util::av_parse_time(&mut timestamp, value, false) >= 0 {
        Some(timestamp)
    } else {
        None
    }
}

/// `av_dict_get(md, key, NULL, 0)` over the `Vec` metadata stand-in
/// (case-insensitive exact key match, first entry wins).
fn meta_get_list<'a>(md: &'a [(String, String)], key: &str) -> Option<&'a str> {
    md.iter()
        .find(|(k, _)| rustmpeg_util::opt::av_strcasecmp(k, key) == 0)
        .map(|(_, v)| v.as_str())
}

/// The `(key, value)` entries of a dictionary (entries without a value are
/// skipped; `mkv_write_simpletag` would pass a NULL string upstream).
fn meta_entries(md: &Option<AVDictionary>) -> Vec<(String, String)> {
    md.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
                .collect()
        })
        .unwrap_or_default()
}

/// Matroska muxer state.
#[derive(Debug, Default)]
pub struct MatroskaMuxer {
    segment_pos: usize,
    info_pos: usize,
    tracks_pos: usize,
    /// Absolute position of the Chapters element written from
    /// `AVFormatContext.chapters` (0 when none).
    chapters_pos: usize,
    /// `mkv->wrote_chapters`: chapters are written at most once.
    wrote_chapters: bool,
    seekhead_pos: usize,
    cluster_pos: usize,
    cues: Vec<(i64, i64, i64)>, // (timecode, track, cluster_pos)
    started: bool,
    cluster_timecode_ms: i64,
    /// WebM mode: DocType "webm" (matroskaenc `IS_WEBM`) instead of
    /// "matroska", DocTypeVersion 2 like upstream's WebM default.
    webm: bool,
    /// DASH mode (matroskaenc `is_dash`): clusters are buffered and
    /// written with a known size on flush, audio packets are cached one
    /// packet deep and audio clusters split at `cluster_time_limit`.
    dash: bool,
    /// Live mode (matroskaenc `is_live`): no SeekHead/Duration in the
    /// header and no Cues bookkeeping.
    live: bool,
    /// `cluster_time_limit` in milliseconds (matroskaenc converts it to
    /// the file clock; the default clock is 1 ms so the value is reused).
    cluster_time_limit_ms: i64,
    /// A Cluster is open (matroskaenc `cluster_pos != -1`).
    cluster_open: bool,
    /// Cluster timestamp (matroskaenc `cluster_pts`, clamped to >= 0).
    cluster_pts_ms: i64,
    /// Buffered Cluster payload (Block elements) for DASH mode - the
    /// `cluster_bc` dynamic buffer of matroskaenc.
    cluster_buf: Vec<u8>,
    /// One-packet audio cache (matroskaenc `cur_audio_pkt`).
    cur_audio_pkt: Option<AVPacket>,
    /// Buffered content of the current Tags element (`mkv->tags.bc`): the
    /// Tag elements written by chapter tags, format tags and stream tags.
    tags_buf: Vec<u8>,
    /// Absolute position of the header Tags element (0 = none).
    tags_pos: usize,
    /// Absolute position of the header Tags element's content (for the
    /// DURATION SimpleTag patches).
    tags_content_pos: usize,
    /// `mkv->wrote_tags`.
    wrote_tags: bool,
    /// `mkv->tracks[i].uid` (TrackUID; the target of stream tags).
    track_uids: Vec<u64>,
    /// `mkv->tracks[i].track_num` (0 for attachment streams, which have no
    /// TrackEntry).
    track_numbers: Vec<u64>,
    /// Absolute position of the Attachments element (0 = none).
    attachments_pos: usize,
    /// `mkv->tracks[i].duration_offset`, relative to the Tags content
    /// (0 = no reserved DURATION slot).
    duration_offsets: Vec<usize>,
    /// `mkv->tracks[i].duration` in stream time_base units
    /// (`FFMAX(ts + duration)` over the stream's packets).
    track_durations: Vec<i64>,
    /// `mkv->tracks[i].ts_offset` (codec-delay offset added to packet
    /// timestamps before writing, in stream time_base units).
    ts_offsets: Vec<i64>,
    /// DURATION SimpleTags assembled by `write_trailer` at their absolute
    /// output position; applied by [`finish_buffer`] because the output is
    /// not seekable.
    duration_patches: Vec<(usize, [u8; DURATION_SIMPLETAG_SIZE])>,
    /// `mkv->flipped_raw_rgb` option (matroskaenc.c, default 0).
    flipped_raw_rgb: bool,
}

impl MatroskaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// WebM output (DocType "webm") - matroskaenc `IS_WEBM`.
    pub fn set_webm(&mut self, webm: bool) {
        self.webm = webm;
    }

    /// DASH output mode - matroskaenc `is_dash`.
    pub fn set_dash(&mut self, dash: bool) {
        self.dash = dash;
    }

    /// Live output mode - matroskaenc `is_live`.
    pub fn set_live(&mut self, live: bool) {
        self.live = live;
    }

    /// Store raw RGB bitmaps bottom-up in VFW mode - matroskaenc
    /// `flipped_raw_rgb`.
    pub fn set_flipped_raw_rgb(&mut self, flipped: bool) {
        self.flipped_raw_rgb = flipped;
    }

    /// `cluster_time_limit` in milliseconds (matroskaenc option, capped
    /// to INT16_MAX ms by the 16-bit block timestamp offset upstream).
    pub fn set_cluster_time_limit(&mut self, ms: i64) {
        self.cluster_time_limit_ms = ms.min(i64::from(i16::MAX));
    }

    /// `mkv_end_cluster()`: close the current Cluster. In DASH mode the
    /// buffered Cluster is written to `io` with its final size.
    pub fn flush_cluster(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if !self.cluster_open {
            return Ok(());
        }
        self.cluster_open = false;
        if self.dash {
            let mut out = Vec::new();
            write_id(&mut out, ID_CLUSTER);
            write_size_min(&mut out, self.cluster_buf.len() as u64);
            out.extend_from_slice(&self.cluster_buf);
            self.cluster_buf.clear();
            io.avio_write(&out)?;
        }
        Ok(())
    }

    fn start_cluster(&mut self, io: &mut dyn AvioWrite, ts_ms: i64) -> Result<(), i32> {
        self.cluster_open = true;
        self.cluster_timecode_ms = ts_ms.max(0);
        self.cluster_pts_ms = ts_ms.max(0);
        if self.dash {
            self.cluster_buf.clear();
            let mut cl = ElemWriter::new();
            cl.uint_elem(0xE7, self.cluster_timecode_ms as u64);
            self.cluster_buf.extend_from_slice(&cl.buf);
            Ok(())
        } else {
            self.cluster_pos = io.avio_tell() as usize;
            let mut cl = ElemWriter::new();
            cl.id(ID_CLUSTER);
            // unknown size cluster (upstream writes size placeholder patched at trailer for seekable; use unknown 0xFF)
            cl.buf.push(0xFF);
            cl.uint_elem(0xE7, self.cluster_timecode_ms as u64);
            io.avio_write(&cl.buf).map(|_| ())
        }
    }

    fn write_block(
        &mut self,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
        ts_ms: i64,
    ) -> Result<(), i32> {
        // SimpleBlock
        let rel_ts = ts_ms - self.cluster_pts_ms;
        let mut block = Vec::new();
        // track number vint (1 byte for <127): the TrackEntry number, which
        // skips attachment streams.
        let tn = self
            .track_numbers
            .get(pkt.stream_index.max(0) as usize)
            .copied()
            .filter(|&n| n != 0)
            .unwrap_or((pkt.stream_index + 1) as u64);
        if tn < 127 {
            block.push(0x80 | tn as u8);
        } else {
            // 2-byte vint: marker 0x40
            block.push(0x40 | ((tn >> 8) as u8 & 0x3F));
            block.push(tn as u8);
        }
        block.extend_from_slice(&(rel_ts as i16).to_be_bytes());
        let keyflag: u8 = if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 { 0x80 } else { 0 };
        block.push(keyflag);
        block.extend_from_slice(pkt.data());
        let mut el = ElemWriter::new();
        el.bytes_elem(0xA3, &block);
        if self.dash {
            self.cluster_buf.extend_from_slice(&el.buf);
            Ok(())
        } else {
            io.avio_write(&el.buf).map(|_| ())
        }
    }

    /// `mkv_write_packet_internal()`: start the Cluster if needed, split on
    /// a 16-bit block timestamp overflow, then write the block.
    fn write_one(
        &mut self,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let ts_ms = self.packet_ts_ms(pkt);
        // mkv_write_packet_internal(): mkv->duration / track->duration are
        // the running maxima of ts + duration in the stream time_base.
        let idx = pkt.stream_index.max(0) as usize;
        let ts = if pkt.pts == rustmpeg_util::AV_NOPTS_VALUE { 0 } else { pkt.pts }
            + self.ts_offsets.get(idx).copied().unwrap_or(0);
        if let Some(d) = self.track_durations.get_mut(idx) {
            *d = (*d).max(ts + pkt.duration.max(0));
        }
        if !self.cluster_open {
            if !self.live {
                let pos = if self.dash { 0 } else { io.avio_tell() };
                // mkv_assemble_cues(): CueTrack is track->track_num.
                let track_num = self
                    .track_numbers
                    .get(idx)
                    .copied()
                    .filter(|&n| n != 0)
                    .unwrap_or((pkt.stream_index + 1) as u64);
                self.cues.push((ts_ms, track_num as i64, pos));
            }
            self.start_cluster(io, ts_ms)?;
        }
        let rel = ts_ms - self.cluster_pts_ms;
        if (rel as i16) as i64 != rel {
            self.flush_cluster(io)?;
            self.start_cluster(io, ts_ms)?;
        }
        self.write_block(io, pkt, ts_ms)
    }

    /// `ts = pkt->pts; ts += track->ts_offset;` in the stream time base,
    /// then rescaled to the millisecond file clock.
    fn packet_ts_ms(&self, pkt: &AVPacket) -> i64 {
        let idx = pkt.stream_index.max(0) as usize;
        let ts = if pkt.pts == rustmpeg_util::AV_NOPTS_VALUE { 0 } else { pkt.pts }
            + self.ts_offsets.get(idx).copied().unwrap_or(0);
        if pkt.time_base.den == 0 || pkt.time_base.num == 0 {
            ts
        } else {
            rustmpeg_util::av_rescale_q(ts, pkt.time_base, AVRational::new(1, 1000))
        }
    }

    fn build_header(&mut self, ctx: &mut AVFormatContext, out: &mut Vec<u8>) -> Result<(), i32> {
        self.chapters_pos = 0;
        self.attachments_pos = 0;
        self.tags_pos = 0;
        self.tags_content_pos = 0;
        self.tags_buf.clear();
        self.track_uids.clear();
        self.track_numbers.clear();
        self.duration_offsets.clear();
        self.track_durations.clear();
        self.ts_offsets = vec![0; ctx.streams.len()];
        self.duration_patches.clear();
        // EBML header
        let mut h = ElemWriter::new();
        h.uint_elem(0x4286, 1); // EBMLVersion
        h.uint_elem(0x42F7, 1); // EBMLReadVersion
        h.uint_elem(0x42F2, 4); // EBMLMaxIDLength
        h.uint_elem(0x42F3, 8); // EBMLMaxSizeLength
        h.str_elem(0x4282, if self.webm { "webm" } else { "matroska" }); // DocType
        h.uint_elem(0x4287, if self.webm { 2 } else { 4 }); // DocTypeVersion
        h.uint_elem(0x4285, 2); // DocTypeReadVersion
        let mut w = ElemWriter::new();
        w.master(ID_EBML_HEADER, &h.buf);
        out.extend_from_slice(&w.buf);

        // Segment (unknown size: 0xFF... 8-byte unknown like upstream? upstream writes unknown size with 8 bytes 0xFF? matroskaenc uses put_ebml_unknown_size... we use 1-byte unknown 0xFF for simplicity compat - oracle demuxer accepts.
        // To match oracle ffprobe parsing either is fine.
        self.segment_pos = out.len();
        write_id(out, ID_SEGMENT);
        out.push(0xFF); // unknown size (1 byte)

        // SeekHead placeholder (Void-filled later by size; wave-5 writes real SeekHead after tracks known positions via two-pass in memory buffer at trailer patch time in bytes buffer)
        // Write SeekHead with 3 entries sized to fit: SeekID(4B id + size + 4B) + SeekPosition(varint)
        // Upstream reserves space; we write placeholder Void of 64 bytes then overwrite at trailer in seekable buffer.
        // Live output (webm_chunk) writes no SeekHead at all (matroskaenc `is_live`).
        if !self.live {
            // `mkv_start_seekhead()` reserves MAX_SEEKHEAD_ENTRIES entries
            // unconditionally (7 * 21 + 14 bytes); the entries themselves
            // (Info, Tracks, Chapters, Tags, Cues) are written by
            // `finish_buffer`.
            let reserve = 161;
            self.seekhead_pos = out.len();
            write_id(out, ID_SEEKHEAD);
            write_size_min(out, reserve);
            let void_start = out.len();
            out.extend_from_slice(&vec![0xECu8; 1]); // Void marker inside (content overwritten at trailer)
            out.resize(void_start + reserve as usize, 0);
        }

        // Info
        self.info_pos = out.len();
        let mut info = ElemWriter::new();
        info.uint_elem(0x2AD7B1, 1_000_000); // TimestampScale
        if let Some(title) = meta_get(&ctx.metadata, "title") {
            info.str_elem(0x7BA9, title); // Title
        }
        info.str_elem(0x4D80, "rustmpeg"); // MuxingApp
        info.str_elem(0x5741, meta_get(&ctx.metadata, "encoding_tool").unwrap_or("rustmpeg")); // WritingApp
        if let Some(creation_time) = creation_time_us(&ctx.metadata) {
            // mkv_write_info(): DateUTC is nanoseconds since 2001-01-01.
            let date_utc = creation_time
                .wrapping_sub(978_307_200_000_000)
                .wrapping_mul(1000);
            info.bytes_elem(ID_DATEUTC, &date_utc.to_be_bytes());
        }
        if !self.live {
            // Duration patched at trailer (placeholder float64)
            info.float64_elem(0x4489, 0.0);
        }
        let mut iw = ElemWriter::new();
        iw.master(ID_INFO, &info.buf);
        out.extend_from_slice(&iw.buf);

        // Tracks
        // Tracks (mkv_write_tracks -> mkv_write_track)
        let tracks_start = out.len();
        let mut tracks = ElemWriter::new();
        let mut nb_tracks = 0u64;
        for (i, st) in ctx.streams.iter().enumerate() {
            self.track_uids.push((i + 1) as u64);
            if st.codecpar.codec_type == AVMEDIA_TYPE_ATTACHMENT {
                // mkv_write_track(): attachments have no TrackEntry.
                self.track_numbers.push(0);
                continue;
            }
            nb_tracks += 1;
            self.track_numbers.push(nb_tracks);
            // matroskaenc's `par` is mutable: `codec_tag` is filled in from
            // the codec tag tables when unset.
            let mut par_owned = st.codecpar.clone();
            let par = &mut par_owned;
            let webm = self.webm;
            let mut te = ElemWriter::new();
            te.uint_elem(0xD7, nb_tracks); // TrackNumber
            te.uid_elem(0x73C5, (i + 1) as u64); // TrackUID
            te.uint_elem(0x9C, 0); // TrackFlagLacing: no lacing (yet)
            if let Some(title) = meta_get_list(&st.metadata, "title") {
                te.str_elem(0x536E, title); // TrackName
            }
            let language = match meta_get_list(&st.metadata, "language") {
                Some(l) if !l.is_empty() => l,
                _ => "und",
            };
            te.str_elem(0x22B59C, language); // TrackLanguage
            // The default value of TrackFlagDefault is 1, so the element is
            // only written when it must be cleared.
            let is_default = st.disposition & disposition::DEFAULT != 0;
            if !is_default {
                te.uint_elem(0x88, 0); // TrackFlagDefault
            }
            if st.disposition & disposition::FORCED != 0 {
                te.uint_elem(0x55AA, 1); // TrackFlagForced
            }
            if !webm {
                if st.disposition & disposition::COMMENT != 0 {
                    te.uint_elem(0x55AF, 1); // TrackFlagCommentary
                }
                if st.disposition & disposition::HEARING_IMPAIRED != 0 {
                    te.uint_elem(0x55AB, 1); // TrackFlagHearingImpaired
                }
                if st.disposition & disposition::VISUAL_IMPAIRED != 0 {
                    te.uint_elem(0x55AC, 1); // TrackFlagVisualImpaired
                }
                let orig_dub = st.disposition & (disposition::ORIGINAL | disposition::DUB);
                if orig_dub != 0 && orig_dub != (disposition::ORIGINAL | disposition::DUB) {
                    te.uint_elem(
                        0x55AE,
                        u64::from(st.disposition & disposition::ORIGINAL != 0),
                    ); // TrackFlagOriginal
                }
            }
            let mut track_type: u64 = match par.codec_type {
                AVMEDIA_TYPE_VIDEO => 1,
                AVMEDIA_TYPE_AUDIO => 2,
                AVMEDIA_TYPE_SUBTITLE => 0x11,
                _ => 0x21,
            };
            let mut native_id = false;
            let mut qt_id = false;
            let mut codec_str_owned: String = if webm {
                if par.codec_id == AV_CODEC_ID_WEBVTT {
                    let (codec_id, ttype) = if st.disposition & disposition::CAPTIONS != 0 {
                        ("D_WEBVTT/CAPTIONS", 0x11u64)
                    } else if st.disposition & disposition::DESCRIPTIONS != 0 {
                        ("D_WEBVTT/DESCRIPTIONS", 0x21)
                    } else if st.disposition & disposition::METADATA != 0 {
                        ("D_WEBVTT/METADATA", 0x21)
                    } else {
                        ("D_WEBVTT/SUBTITLES", 0x11)
                    };
                    track_type = ttype;
                    native_id = true;
                    codec_id.to_string()
                } else {
                    match crate::codec_tags::webm_string_for_codec(par.codec_id) {
                        Some(s) => {
                            native_id = true;
                            s.to_string()
                        }
                        // "Only VP8 or VP9 or AV1 video and Vorbis or Opus
                        // audio and WebVTT subtitles are supported for WebM."
                        None => return Err(averror(EINVAL)),
                    }
                }
            } else {
                // "look for a codec ID string specific to mkv to use, if none
                // are found, use AVI codes"
                if par.codec_id == AV_CODEC_ID_JPEG2000 {
                    // JPEG2000 is actually supported natively in Matroska,
                    // yet upstream uses the VfW way to mux it for compatibility
                    // with old demuxers.
                    String::new()
                } else if par.codec_id != AV_CODEC_ID_RAWVIDEO || par.codec_tag != 0 {
                    match mkv_string_for_codec(par.codec_id) {
                        Some(s) => {
                            native_id = true;
                            s.to_string()
                        }
                        None => String::new(),
                    }
                } else {
                    // Local behaviour kept from the existing muxer:
                    // allow_raw_vfw is off upstream, but this crate has
                    // always written rawvideo as native V_UNCOMPRESSED.
                    native_id = true;
                    "V_UNCOMPRESSED".to_string()
                }
            };
            if !webm && !native_id {
                match par.codec_type {
                    AVMEDIA_TYPE_VIDEO => {
                        // matroskaenc.c: `qt_id` selection for QuickTime-only
                        // codecs (SVQ1, SVQ3, Cinepak, or mov-only tags).
                        if ff_codec_get_tag(MOV_VIDEO_TAGS, par.codec_id) != 0
                            && ((ff_codec_get_tag(BMP_TAGS, par.codec_id) == 0
                                && par.codec_id != AV_CODEC_ID_RAWVIDEO)
                                || par.codec_id == AV_CODEC_ID_SVQ1
                                || par.codec_id == AV_CODEC_ID_SVQ3
                                || par.codec_id == AV_CODEC_ID_CINEPAK)
                        {
                            qt_id = true;
                        }
                        if qt_id {
                            codec_str_owned = "V_QUICKTIME".to_string();
                        } else {
                            // if there is no mkv-specific codec ID, use VFW mode
                            codec_str_owned = "V_MS/VFW/FOURCC".to_string();
                        }
                    }
                    AVMEDIA_TYPE_AUDIO => {
                        // no mkv-specific ID, use ACM mode
                        codec_str_owned = "A_MS/ACM".to_string();
                    }
                    AVMEDIA_TYPE_SUBTITLE => {
                        // "Subtitle codec %s (%d) is not supported."
                        return Err(averror(ENOSYS));
                    }
                    _ => {}
                }
            }
            te.str_elem(0x86, &codec_str_owned); // CodecID
            match par.codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    te.uint_elem(0x83, track_type); // TrackType: video
                    let frame_rate = if st.avg_frame_rate.num > 0 && st.avg_frame_rate.den > 0 {
                        st.avg_frame_rate
                    } else if st.r_frame_rate.num > 0 && st.r_frame_rate.den > 0 {
                        st.r_frame_rate
                    } else {
                        AVRational::new(0, 1)
                    };
                    if frame_rate.num > 0 {
                        // mkv_write_default_duration(av_inv_q(frame_rate)).
                        let dur = AVRational::new(frame_rate.den, frame_rate.num);
                        let ns = 1_000_000_000i64 * i64::from(dur.num) / i64::from(dur.den);
                        te.uint_elem(0x23E383, ns as u64); // TrackDefaultDuration
                    }
                    let mut vid = ElemWriter::new();
                    vid.uint_elem(0xB0, par.width as u64); // PixelWidth
                    vid.uint_elem(0xBA, par.height as u64); // PixelHeight
                    Self::write_field_order(&mut vid, webm, par.field_order);
                    // DisplayWidth/Height (single source view or DAR).
                    let cropped_w = par.width;
                    let cropped_h = par.height;
                    if st.sample_aspect_ratio.num != 0 && st.sample_aspect_ratio.den != 0 {
                        let d_width = rustmpeg_util::av_rescale(
                            cropped_w as i64,
                            i64::from(st.sample_aspect_ratio.num),
                            i64::from(st.sample_aspect_ratio.den),
                        );
                        if d_width != cropped_w as i64 {
                            if webm {
                                vid.uint_elem(0x54B0, d_width as u64);
                                vid.uint_elem(0x54BA, cropped_h as u64);
                            } else {
                                let (n, d, _) = rustmpeg_util::av_reduce(
                                    cropped_w as i64 * i64::from(st.sample_aspect_ratio.num),
                                    cropped_h as i64 * i64::from(st.sample_aspect_ratio.den),
                                    1024 * 1024,
                                );
                                vid.uint_elem(0x54B0, n as u64);
                                vid.uint_elem(0x54BA, d as u64);
                                vid.uint_elem(0x54B2, 3); // DisplayUnit: DAR
                            }
                        }
                    } else if !webm {
                        vid.uint_elem(0x54B2, 4); // DisplayUnit: unknown
                    }
                    if par.codec_id == AV_CODEC_ID_RAWVIDEO {
                        vid.bytes_elem(0x2EB524, &pix_fmt_fourcc(par.format)); // ColourSpace
                    }
                    Self::write_video_color(&mut vid, par);
                    te.master(0xE0, &vid.buf); // Video
                }
                AVMEDIA_TYPE_AUDIO => {
                    if par.initial_padding != 0 {
                        let codec_delay = rustmpeg_util::av_rescale_q(
                            i64::from(par.initial_padding),
                            AVRational::new(1, par.sample_rate),
                            AVRational::new(1, 1_000_000_000),
                        );
                        if codec_delay < 0 {
                            return Err(averror(EINVAL));
                        }
                        te.uint_elem(0x56AA, codec_delay as u64); // CodecDelay
                        // mkv_write_track(): track->ts_offset, used to shift
                        // packet timestamps before writing.
                        self.ts_offsets[i] = rustmpeg_util::av_rescale_q(
                            i64::from(par.initial_padding),
                            AVRational::new(1, par.sample_rate),
                            st.time_base,
                        );
                    }
                    if par.codec_id == AV_CODEC_ID_OPUS {
                        te.uint_elem(0x56BB, 80_000_000); // SeekPreRoll (80 ms)
                    }
                    te.uint_elem(0x83, track_type); // TrackType: audio
                    let frame_samples = par.frame_size.max(0);
                    if frame_samples > 0 && par.sample_rate > 0 {
                        te.uint_elem(
                            0x23E383,
                            (1_000_000_000i64 * i64::from(frame_samples)
                                / i64::from(par.sample_rate)) as u64,
                        ); // TrackDefaultDuration
                    }
                    let mut aud = ElemWriter::new();
                    aud.uint_elem(0x9F, par.ch_layout.nb_channels.max(1) as u64); // Channels
                    aud.float64_elem(0xB5, par.sample_rate as f64); // SamplingFrequency
                    let mut bit_depth = 0;
                    if par.bits_per_raw_sample > 0 {
                        bit_depth = par.bits_per_raw_sample;
                    } else if par.format >= 0 {
                        bit_depth = rustmpeg_util::av_get_bytes_per_sample(par.format) << 3;
                    }
                    if bit_depth == 0 {
                        bit_depth = par.bits_per_coded_sample;
                    }
                    if bit_depth > 0 {
                        aud.uint_elem(0x6264, bit_depth as u64); // BitDepth
                    }
                    te.master(0xE1, &aud.buf); // Audio
                }
                AVMEDIA_TYPE_SUBTITLE => {
                    te.uint_elem(0x83, track_type); // TrackType: subtitle
                    if !webm && st.disposition & disposition::DESCRIPTIONS != 0 {
                        te.uint_elem(0x55AD, 1); // TrackFlagTextDescriptions
                    }
                }
                _ => {
                    te.uint_elem(0x83, track_type); // TrackType: metadata
                }
            }
            // mkv_assemble_codecprivate / mkv_put_codecprivate.
            let private =
                Self::mkv_assemble_codecprivate(par, native_id, qt_id, self.flipped_raw_rgb)?;
            if !private.is_empty() {
                te.bytes_elem(0x63A2, &private); // CodecPrivate
            }
            tracks.master(0xAE, &te.buf); // TrackEntry
        }
        if nb_tracks > 0 {
            // mkv_write_tracks(): no Tracks element for an attachments-only
            // file.
            self.tracks_pos = tracks_start;
            let mut tw = ElemWriter::new();
            tw.master(ID_TRACKS, &tracks.buf);
            out.extend_from_slice(&tw.buf);
        }
        let _ = &mut iw;

        // Chapters (mkv_write_chapters) come after Tracks and before
        // Attachments/Tags. Chapter tags go into the Tags buffer.
        let chapters_pos = out.len();
        if self.write_chapters(ctx, out)? {
            self.chapters_pos = chapters_pos;
        }

        // Attachments (mkv_write_attachments), after Chapters and before
        // Tags.
        let attachments_pos = out.len();
        if self.write_attachments(ctx, out)? {
            self.attachments_pos = attachments_pos;
        }

        // Tags (mkv_write_tags), after Chapters/Attachments.
        let tags_pos = out.len();
        if self.write_tags(ctx, out) {
            self.tags_pos = tags_pos;
        }
        Ok(())
    }

    /// `mkv_write_simpletag()`: uppercase the key (spaces become `_`),
    /// split off a trailing `-lang` suffix that names a language (which is
    /// then written as TagLanguage) and emit TagName/TagLanguage/TagString.
    fn write_simpletag(w: &mut ElemWriter, key: &str, value: &str) {
        let mut key = key.to_string();
        let mut lang: Option<&str> = None;
        if let Some(pos) = key.rfind('-') {
            if let Some(l) = ff_convert_lang_to(&key[pos + 1..], AV_LANG_ISO639_2_BIBL) {
                lang = Some(l);
                key.truncate(pos);
            }
        }
        let key: String = key
            .chars()
            .map(|c| match c {
                ' ' => '_',
                'a'..='z' => c.to_ascii_uppercase(),
                _ => c,
            })
            .collect();
        let mut tag = ElemWriter::new();
        tag.str_elem(ID_TAGNAME, &key);
        if let Some(lang) = lang {
            tag.str_elem(ID_TAGLANG, lang);
        }
        tag.str_elem(ID_TAGSTRING, value);
        w.master(ID_SIMPLETAG, &tag.buf);
    }

    /// `mkv_check_tag_name()`: names handled elsewhere (Info/Track
    /// elements) are not duplicated as tags.
    fn check_tag_name(name: &str, elementid: u32) -> bool {
        fn ne(a: &str, b: &str) -> bool {
            rustmpeg_util::opt::av_strcasecmp(a, b) != 0
        }
        ne(name, "title")
            && ne(name, "stereo_mode")
            && ne(name, "creation_time")
            && ne(name, "encoding_tool")
            && ne(name, "duration")
            && (elementid != ID_TAGTARGETS_TRACKUID || ne(name, "language"))
            && (elementid != ID_TAGTARGETS_ATTACHUID
                || (ne(name, "filename") && ne(name, "mimetype")))
    }

    /// `mkv_write_tag()`: append one Tag element (Targets + SimpleTags and,
    /// when `reserved_size` is nonzero, a trailing Void for the DURATION
    /// SimpleTag patched by the trailer) to `tags`. Returns the number of
    /// bytes appended (0 when nothing was written).
    fn write_tag(
        tags: &mut Vec<u8>,
        metadata: &[(String, String)],
        elementid: u32,
        uid: u64,
        reserved_size: usize,
    ) -> usize {
        let mut content = ElemWriter::new();
        // mkv_write_tag_targets()
        let mut targets = ElemWriter::new();
        if elementid != 0 {
            targets.uid_elem(elementid, uid);
        }
        content.master(ID_TAGTARGETS, &targets.buf);
        let mut tag_written = false;
        for (key, value) in metadata {
            if Self::check_tag_name(key, elementid) {
                Self::write_simpletag(&mut content, key, value);
                tag_written = true;
            }
        }
        if reserved_size != 0 {
            put_ebml_void(&mut content.buf, reserved_size);
        } else if !tag_written {
            return 0;
        }
        let mut tag = ElemWriter::new();
        tag.bytes_elem(ID_TAG, &content.buf);
        let n = tag.buf.len();
        tags.extend_from_slice(&tag.buf);
        n
    }

    /// `mkv_write_tags()`: convert generic metadata names to their Matroska
    /// spellings, write the format tag, one tag per (non-attachment) stream
    /// with a reserved DURATION slot, then the Tags element itself.
    /// Returns whether a Tags element was written.
    fn write_tags(&mut self, ctx: &mut AVFormatContext, out: &mut Vec<u8>) -> bool {
        self.wrote_tags = true;
        // ff_metadata_conv_ctx(s, ff_mkv_metadata_conv, NULL)
        let conv: Option<MetadataConv> = Some(MKV_METADATA_CONV);
        metadata_conv(&mut ctx.metadata, conv, None);
        for st in &mut ctx.streams {
            list_metadata_conv(&mut st.metadata, conv, None);
        }
        for c in &mut ctx.chapters {
            list_metadata_conv(&mut c.metadata, conv, None);
        }

        // Format-level tag: empty Targets.
        let entries = meta_entries(&ctx.metadata);
        Self::write_tag(&mut self.tags_buf, &entries, 0, 0, 0);

        // Stream tags, with the DURATION slot when the output is seekable
        // (modelled as !live: the buffer is patched by `finish_buffer`).
        let seekable = !self.live;
        self.duration_offsets = vec![0; ctx.streams.len()];
        self.track_durations = vec![0; ctx.streams.len()];
        for i in 0..ctx.streams.len() {
            if ctx.streams[i].codecpar.codec_type == AVMEDIA_TYPE_ATTACHMENT {
                continue;
            }
            let reserved = if seekable { DURATION_SIMPLETAG_SIZE } else { 0 };
            let entries = ctx.streams[i].metadata.clone();
            let before = self.tags_buf.len();
            let n = Self::write_tag(
                &mut self.tags_buf,
                &entries,
                ID_TAGTARGETS_TRACKUID,
                self.track_uids.get(i).copied().unwrap_or(0),
                reserved,
            );
            if reserved != 0 && n != 0 {
                self.duration_offsets[i] = before + n - reserved;
            }
        }
        // Attachment tags: ATTACHUID targets, no reserved DURATION slot.
        let nb_attachments = ctx
            .streams
            .iter()
            .filter(|st| st.codecpar.codec_type == AVMEDIA_TYPE_ATTACHMENT)
            .count();
        if nb_attachments > 0 && !self.webm {
            for i in 0..ctx.streams.len() {
                if ctx.streams[i].codecpar.codec_type != AVMEDIA_TYPE_ATTACHMENT {
                    continue;
                }
                let entries = ctx.streams[i].metadata.clone();
                Self::write_tag(
                    &mut self.tags_buf,
                    &entries,
                    ID_TAGTARGETS_ATTACHUID,
                    self.track_uids.get(i).copied().unwrap_or(0),
                    0,
                );
            }
        }

        if self.tags_buf.is_empty() {
            return false;
        }
        let tags_start = out.len();
        let mut w = ElemWriter::new();
        w.master(ID_TAGS, &self.tags_buf);
        out.extend_from_slice(&w.buf);
        self.tags_content_pos = tags_start + w.buf.len() - self.tags_buf.len();
        true
    }

    /// `mkv_write_attachments()`: `Attachments > AttachedFile` for every
    /// attachment stream: `FileDescription` (metadata "title"), `FileName`,
    /// `FileMimeType`, `FileData` (extradata) and `FileUID` (TrackUID).
    /// WebM has no attachments (`mkv_write_header` skips the call);
    /// returns whether an Attachments element was written.
    fn write_attachments(&self, ctx: &AVFormatContext, out: &mut Vec<u8>) -> Result<bool, i32> {
        let nb_attachments = ctx
            .streams
            .iter()
            .filter(|st| st.codecpar.codec_type == AVMEDIA_TYPE_ATTACHMENT)
            .count();
        if nb_attachments == 0 || self.webm {
            return Ok(false);
        }
        let mut files = ElemWriter::new();
        for (i, st) in ctx.streams.iter().enumerate() {
            if st.codecpar.codec_type != AVMEDIA_TYPE_ATTACHMENT {
                continue;
            }
            let mut file = ElemWriter::new();
            if let Some(title) = meta_get_list(&st.metadata, "title") {
                file.str_elem(0x467E, title); // FileDescription
            }
            let Some(filename) = meta_get_list(&st.metadata, "filename") else {
                // "Attachment stream %d has no filename tag."
                return Err(averror(EINVAL));
            };
            file.str_elem(0x466E, filename); // FileName
            let Some(mimetype) = attachments::get_mimetype(st) else {
                // get_mimetype() is validated by mkv_init() upstream; the
                // release-build av_assert0() is reported as EINVAL here.
                return Err(averror(EINVAL));
            };
            file.str_elem(0x4660, mimetype); // FileMimeType
            file.bytes_elem(0x465C, &st.codecpar.extradata); // FileData
            file.uid_elem(0x46AE, self.track_uids.get(i).copied().unwrap_or(0)); // FileUID
            files.master(0x61A7, &file.buf); // AttachedFile
        }
        let mut w = ElemWriter::new();
        w.master(ID_ATTACHMENTS, &files.buf);
        out.extend_from_slice(&w.buf);
        Ok(true)
    }

    /// `mkv_write_trailer()`'s per-track DURATION SimpleTag patch: format the
    /// accumulated track duration and remember the bytes at their absolute
    /// output position for [`finish_buffer`].
    fn patch_track_durations(&mut self, ctx: &AVFormatContext) {
        self.duration_patches.clear();
        for (i, &rel) in self.duration_offsets.iter().enumerate() {
            if rel == 0 {
                continue;
            }
            let Some(st) = ctx.streams.get(i) else { continue };
            let duration = self.track_durations.get(i).copied().unwrap_or(0);
            let tb = st.time_base;
            let duration_sec = if tb.den != 0 {
                // av_q2d(st->time_base) * track->duration, same order as C.
                duration as f64 * (f64::from(tb.num) / f64::from(tb.den))
            } else {
                0.0
            };
            // snprintf("%02d:%02d:%012.9f"), then the TagString payload is
            // DURATION_STRING_LENGTH bytes including the NUL terminator.
            let text = format!(
                "{:02}:{:02}:{:012.9}",
                duration_sec as i64 / 3600,
                (duration_sec as i64 / 60) % 60,
                duration_sec % 60.0
            );
            let mut duration_string = [0u8; DURATION_STRING_LENGTH];
            let n = text.len().min(DURATION_STRING_LENGTH);
            duration_string[..n].copy_from_slice(&text.as_bytes()[..n]);
            let mut content = ElemWriter::new();
            content.str_elem(ID_TAGNAME, "DURATION");
            content.bytes_elem(ID_TAGSTRING, &duration_string);
            let mut simpletag = ElemWriter::new();
            simpletag.master(ID_SIMPLETAG, &content.buf);
            let abs = self.tags_content_pos + rel;
            let mut patch = [0u8; DURATION_SIMPLETAG_SIZE];
            let n = simpletag.buf.len().min(DURATION_SIMPLETAG_SIZE);
            patch[..n].copy_from_slice(&simpletag.buf[..n]);
            self.duration_patches.push((abs, patch));
        }
    }

    /// `mkv_new_chapter_ids_needed()`: ids are regenerated (i + 1) when any
    /// chapter has id 0 or shares its id with an earlier chapter.
    fn new_chapter_ids_needed(ctx: &AVFormatContext) -> bool {
        for (i, c) in ctx.chapters.iter().enumerate() {
            if c.id == 0 {
                return true;
            }
            if ctx.chapters[..i].iter().any(|prev| prev.id == c.id) {
                return true;
            }
        }
        false
    }

    /// `mkv_write_chapters()`: Chapters > EditionEntry
    /// (EditionFlagDefault unless WebM) > ChapterAtom(UID, TimeStart,
    /// TimeEnd, ChapterDisplay(ChapString, ChapLanguage "und")).
    /// Chapter metadata that survives `mkv_check_tag_name` is written as a
    /// Tag targeted at the ChapterUID: into the pending Tags buffer while
    /// the header is assembled, or into a fresh Tags element after the
    /// Chapters element once `mkv_write_tags()` already ran (trailer path).
    fn write_chapters(&mut self, ctx: &AVFormatContext, out: &mut Vec<u8>) -> Result<bool, i32> {
        if ctx.chapters.is_empty() || self.wrote_chapters {
            return Ok(false);
        }
        let scale = AVRational::new(1, 1_000_000_000);
        let create_new_ids = Self::new_chapter_ids_needed(ctx);
        let mut chapters = ElemWriter::new();
        let mut edition = ElemWriter::new();
        let mut dyn_tags: Vec<u8> = Vec::new();
        if !self.webm {
            edition.uint_elem(0x45DB, 1); // EditionFlagDefault
        }
        for (i, c) in ctx.chapters.iter().enumerate() {
            let chapterstart = rustmpeg_util::av_rescale_q(c.start, c.time_base, scale);
            let chapterend = rustmpeg_util::av_rescale_q(c.end, c.time_base, scale);
            if chapterstart < 0 || chapterstart > chapterend || chapterend < 0 {
                return Err(rustmpeg_util::AVERROR_INVALIDDATA);
            }
            let uid: u64 = if create_new_ids { i as u64 + 1 } else { c.id as u64 };
            let mut atom = ElemWriter::new();
            atom.uint_elem(0x73C4, uid); // ChapterUID
            atom.uint_elem(0x91, chapterstart as u64); // ChapterTimeStart
            atom.uint_elem(0x92, chapterend as u64); // ChapterTimeEnd
            if let Some((_, title)) = c.metadata.iter().find(|(k, _)| k == "title") {
                let mut disp = ElemWriter::new();
                disp.str_elem(0x85, title); // ChapString
                disp.str_elem(0x437C, "und"); // ChapLanguage
                atom.master(0x80, &disp.buf); // ChapterDisplay
            }
            edition.master(0xB6, &atom.buf); // ChapterAtom

            if !self.webm {
                // ff_metadata_conv(&c->metadata, ff_mkv_metadata_conv, NULL)
                let mut cm = c.metadata.clone();
                list_metadata_conv(&mut cm, Some(MKV_METADATA_CONV), None);
                let tags = if self.wrote_tags {
                    &mut dyn_tags
                } else {
                    &mut self.tags_buf
                };
                Self::write_tag(tags, &cm, ID_TAGTARGETS_CHAPTERUID, uid, 0);
            }
        }
        chapters.master(0x45B9, &edition.buf); // EditionEntry
        let mut w = ElemWriter::new();
        w.master(ID_CHAPTERS, &chapters.buf);
        out.extend_from_slice(&w.buf);
        if !dyn_tags.is_empty() {
            // mkv_write_chapters(): tags written after mkv_write_tags() end
            // up in a second Tags element right after Chapters.
            let mut tw = ElemWriter::new();
            tw.master(ID_TAGS, &dyn_tags);
            out.extend_from_slice(&tw.buf);
        }
        self.wrote_chapters = true;
        Ok(true)
    }
}

fn pix_fmt_fourcc(fmt: i32) -> [u8; 4] {
    match fmt {
        rustmpeg_util::AV_PIX_FMT_YUV420P => *b"I420",
        rustmpeg_util::AV_PIX_FMT_RGB24 => *b"RGB\0",
        rustmpeg_util::AV_PIX_FMT_BGR24 => *b"BGR\0",
        rustmpeg_util::AV_PIX_FMT_GRAY8 => *b"Y800",
        _ => *b"I420",
    }
}


impl MatroskaMuxer {
    /// `put_xiph_size()`: Xiph lacing size (255 chunks plus the remainder).
    fn put_xiph_size(out: &mut Vec<u8>, size: usize) {
        for _ in 0..size / 255 {
            out.push(255);
        }
        out.push((size % 255) as u8);
    }

    /// `avpriv_split_xiph_headers` (libavcodec/xiph.c): the 16-bit form and
    /// the `0x02` lacing form.
    fn split_xiph_headers(
        extradata: &[u8],
        first_header_size: usize,
    ) -> Option<([&[u8]; 3], [usize; 3])> {
        let mut start: [&[u8]; 3] = [&[], &[], &[]];
        let mut len = [0usize; 3];
        if extradata.len() >= 6
            && u16::from_be_bytes([extradata[0], extradata[1]]) as usize == first_header_size
        {
            let mut p = 0usize;
            let mut overall_len = 6usize;
            for i in 0..3 {
                len[i] = u16::from_be_bytes([extradata[p], extradata[p + 1]]) as usize;
                p += 2;
                if p + len[i] > extradata.len() {
                    return None;
                }
                start[i] = &extradata[p..p + len[i]];
                p += len[i];
                if overall_len > extradata.len() - len[i] {
                    return None;
                }
                overall_len += len[i];
            }
        } else if extradata.len() >= 3 && extradata[0] == 2 {
            let mut p = 1usize;
            let mut overall_len = 3usize;
            for i in 0..2 {
                len[i] = 0;
                while overall_len < extradata.len() && extradata[p] == 0xFF {
                    len[i] += 0xFF;
                    overall_len += 0x100;
                    p += 1;
                }
                if p >= extradata.len() {
                    return None;
                }
                len[i] += extradata[p] as usize;
                overall_len += extradata[p] as usize;
                if overall_len > extradata.len() {
                    return None;
                }
                p += 1;
            }
            len[2] = extradata.len() - overall_len;
            start[0] = &extradata[p..];
            start[1] = &extradata[p + len[0]..];
            start[2] = &extradata[p + len[0] + len[1]..];
        } else {
            return None;
        }
        Some((start, len))
    }

    /// `put_xiph_codecpriv()`.
    fn put_xiph_codecpriv(out: &mut Vec<u8>, codec_id: i32, extradata: &[u8]) -> Result<(), i32> {
        let first_header_size = if codec_id == AV_CODEC_ID_VORBIS { 30 } else { 42 };
        let Some((headers, lens)) = Self::split_xiph_headers(extradata, first_header_size) else {
            return Err(AVERROR_INVALIDDATA);
        };
        out.push(2); // number of packets - 1
        Self::put_xiph_size(out, lens[0]);
        Self::put_xiph_size(out, lens[1]);
        for (header, len) in headers.iter().zip(lens.iter()) {
            out.extend_from_slice(&header[..*len]);
        }
        Ok(())
    }

    /// `ff_flac_is_native_layout`: the eight FLAC channel orders.
    fn flac_is_native_layout(mask: u64) -> bool {
        matches!(mask, 0x4 | 0x3 | 0x7 | 0x33 | 0x607 | 0x60F | 0x70F | 0x63F)
    }

    /// `put_flac_codecpriv()`: `fLaC` + STREAMINFO, plus a Vorbis comment
    /// carrying the channel mask when the layout is not FLAC-native.
    fn put_flac_codecpriv(out: &mut Vec<u8>, par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<(), i32> {
        const FLAC_STREAMINFO_SIZE: usize = 34;
        if par.extradata.len() < FLAC_STREAMINFO_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let mask = par.ch_layout.mask;
        let write_comment = mask != 0 && mask & !0x3FFFF == 0 && !Self::flac_is_native_layout(mask);
        out.extend_from_slice(b"fLaC");
        out.push(if write_comment { 0x00 } else { 0x80 });
        out.extend_from_slice(&[0x00, 0x00, 0x22]);
        out.extend_from_slice(&par.extradata[..FLAC_STREAMINFO_SIZE]);
        if write_comment {
            let vendor = b"rustmpeg";
            let mut vc = Vec::new();
            vc.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
            vc.extend_from_slice(vendor);
            vc.extend_from_slice(&1u32.to_le_bytes());
            let entry = format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x{mask:X}");
            vc.extend_from_slice(&(entry.len() as u32).to_le_bytes());
            vc.extend_from_slice(entry.as_bytes());
            out.push(0x84); // VORBIS_COMMENT, last block
            out.extend_from_slice(&(vc.len() as u32).to_be_bytes()[1..]);
            out.extend_from_slice(&vc);
        }
        Ok(())
    }

    /// `mkv_write_field_order()`.
    fn write_field_order(w: &mut ElemWriter, webm: bool, order: i32) {
        use rustmpeg_codec_core::codec_par::field_order as fo;
        match order {
            fo::UNKNOWN => {
                if webm {
                    w.uint_elem(0x9A, 0); // VideoFlagInterlaced: undetermined
                }
            }
            fo::PROGRESSIVE => w.uint_elem(0x9A, 2),
            fo::TT | fo::BB | fo::TB | fo::BT => {
                w.uint_elem(0x9A, 1); // interlaced
                let v = match order {
                    fo::TT => 1,
                    fo::BB => 6,
                    fo::TB => 9,
                    fo::BT => 14,
                    _ => 2,
                };
                w.uint_elem(0x9D, v); // VideoFieldOrder
            }
            _ => {}
        }
    }

    /// `mkv_write_video_color()` (the plain codecpar fields; mastering
    /// display / content light side data has no local AVStream home).
    fn write_video_color(w: &mut ElemWriter, par: &rustmpeg_codec_core::codec_par::AVCodecParameters) {
        use rustmpeg_codec_core::codec_par::color as c;
        if par.color_trc != c::TRC_UNSPECIFIED && par.color_trc < 19 {
            w.uint_elem(0x55BA, par.color_trc as u64);
        }
        if par.color_space != c::SPC_UNSPECIFIED && par.color_space < 15 {
            w.uint_elem(0x55B1, par.color_space as u64);
        }
        if par.color_primaries != c::PRIM_UNSPECIFIED && par.color_primaries < 23 {
            w.uint_elem(0x55BB, par.color_primaries as u64);
        }
        if par.color_range != c::RANGE_UNSPECIFIED && par.color_range < 3 {
            w.uint_elem(0x55B9, par.color_range as u64);
        }
    }

    /// `mkv_assemble_codecprivate()` (matroskaenc.c): dispatch on the native
    /// id / QuickTime id flags, otherwise build a VFW BITMAPINFOHEADER for
    /// video or a WAVEFORMATEX for audio.
    fn mkv_assemble_codecprivate(
        par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
        native_id: bool,
        qt_id: bool,
        flipped_raw_rgb: bool,
    ) -> Result<Vec<u8>, i32> {
        if native_id {
            return Self::assemble_native_codecprivate(par);
        }
        let mut out = Vec::new();
        match par.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                let ex = &par.extradata;
                if qt_id {
                    if par.codec_tag == 0 {
                        par.codec_tag = ff_codec_get_tag(MOV_VIDEO_TAGS, par.codec_id);
                    }
                    let ex_fourcc = if ex.len() >= 8 {
                        u32::from_le_bytes([ex[4], ex[5], ex[6], ex[7]])
                    } else {
                        0
                    };
                    if ff_codec_get_id(MOV_VIDEO_TAGS, par.codec_tag) == par.codec_id
                        && (ex.is_empty()
                            || ff_codec_get_id(MOV_VIDEO_TAGS, ex_fourcc) != par.codec_id)
                    {
                        out.extend_from_slice(&(0x5au32 + ex.len() as u32).to_be_bytes());
                        out.extend_from_slice(&par.codec_tag.to_le_bytes());
                        out.resize(out.len() + (0x5a - 8), 0);
                    }
                    out.extend_from_slice(ex);
                } else {
                    // "codec %s is not supported by this format" (warning
                    // only) when ff_codec_get_tag(ff_codec_bmp_tags, ...) is 0.
                    let _has_bmp_tag = ff_codec_get_tag(BMP_TAGS, par.codec_id) != 0;
                    if par.codec_tag == 0 {
                        par.codec_tag = ff_codec_get_tag(BMP_TAGS, par.codec_id);
                    }
                    if par.codec_tag == 0 && par.codec_id != AV_CODEC_ID_RAWVIDEO {
                        // "No bmp codec tag found for codec %s"
                        return Err(averror(EINVAL));
                    }
                    ff_put_bmp_header(&mut out, par, false, false, flipped_raw_rgb);
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                let tag = ff_codec_get_tag(WAV_TAGS, par.codec_id);
                if tag == 0 {
                    // "No wav codec tag found for codec %s"
                    return Err(averror(EINVAL));
                }
                if par.codec_tag == 0 {
                    par.codec_tag = tag;
                }
                ff_put_wav_header(par, &mut out, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX)?;
            }
            _ => {}
        }
        Ok(out)
    }

    /// `mkv_assemble_native_codecprivate()` for the native-id path (kept as
    /// the entry point used by the existing unit tests).
    #[cfg(test)]
    fn assemble_codecprivate(
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<Vec<u8>, i32> {
        Self::assemble_native_codecprivate(par)
    }

    /// `mkv_assemble_native_codecprivate()`.
    fn assemble_native_codecprivate(
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<Vec<u8>, i32> {
        let ex = &par.extradata;
        let mut out = Vec::new();
        match par.codec_id {
            AV_CODEC_ID_VORBIS | AV_CODEC_ID_THEORA => {
                Self::put_xiph_codecpriv(&mut out, par.codec_id, ex)?;
            }
            AV_CODEC_ID_AV1 => {
                if !ex.is_empty() {
                    let mut pb = avio_open_dyn_buf();
                    let ret = rustmpeg_format_core::av1::ff_isom_write_av1c(&mut pb, ex, true);
                    if ret < 0 {
                        return Err(ret);
                    }
                    let (_n, buf) = avio_get_dyn_buf(&mut pb);
                    out = buf;
                }
            }
            AV_CODEC_ID_FLAC => Self::put_flac_codecpriv(&mut out, par)?,
            AV_CODEC_ID_WAVPACK => {
                if ex.len() == 2 {
                    out.extend_from_slice(ex);
                } else {
                    out.extend_from_slice(&0x0410u16.to_le_bytes());
                }
            }
            AV_CODEC_ID_H264 => {
                let mut pb = avio_open_dyn_buf();
                let ret = rustmpeg_format_core::avc::ff_isom_write_avcc(&mut pb, ex);
                if ret < 0 {
                    return Err(ret);
                }
                let (_n, buf) = avio_get_dyn_buf(&mut pb);
                out = buf;
            }
            AV_CODEC_ID_ALAC => {
                if ex.len() < 36 {
                    return Err(AVERROR_INVALIDDATA);
                }
                out.extend_from_slice(&ex[12..]);
            }
            AV_CODEC_ID_AAC => out.extend_from_slice(ex),
            AV_CODEC_ID_ARIB_CAPTION => {
                use rustmpeg_codec_core::profiles::{
                    AV_PROFILE_ARIB_PROFILE_A, AV_PROFILE_ARIB_PROFILE_C,
                };
                let (stream_identifier, data_component_id) = match par.profile {
                    AV_PROFILE_ARIB_PROFILE_A => (0x30u8, 0x0008u16),
                    AV_PROFILE_ARIB_PROFILE_C => (0x87, 0x0012),
                    _ => return Err(AVERROR_INVALIDDATA),
                };
                out.push(stream_identifier);
                out.extend_from_slice(&data_component_id.to_be_bytes());
            }
            _ => {
                if par.codec_id == AV_CODEC_ID_PRORES && par.codec_tag != 0 {
                    out.extend_from_slice(&par.codec_tag.to_le_bytes());
                } else if !ex.is_empty() && par.codec_id != AV_CODEC_ID_TTA {
                    out.extend_from_slice(ex);
                }
            }
        }
        Ok(out)
    }
}

impl OutputFormat for MatroskaMuxer {
    fn name(&self) -> &'static str {
        "matroska"
    }

    fn long_name(&self) -> &'static str {
        "Matroska"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        // Build into memory then write (io may be MemoryIo in tests/CLI)
        let mut buf = Vec::new();
        self.build_header(ctx, &mut buf)?;
        io.avio_write(&buf)?;
        self.started = true;
        ctx.format_name = "matroska".to_string();
        Ok(())
    }

    fn write_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        // check_packet(): attachment streams carry no packets.
        if ctx
            .streams
            .get(pkt.stream_index.max(0) as usize)
            .is_some_and(|st| st.codecpar.codec_type == AVMEDIA_TYPE_ATTACHMENT)
        {
            return Err(averror(EINVAL));
        }
        let codec_type = ctx
            .streams
            .get(pkt.stream_index.max(0) as usize)
            .map_or(0, |s| s.codecpar.codec_type);
        if self.dash && self.cluster_open {
            // mkv_write_packet(): cluster split rules.
            let cluster_time = self.packet_ts_ms(pkt) - self.cluster_pts_ms;
            let keyframe = pkt.flags & rustmpeg_util::pkt_flag::KEY != 0;
            let start_new_cluster = if codec_type == AVMEDIA_TYPE_VIDEO {
                // WebM DASH: first block of every Cluster is a key frame.
                keyframe
            } else if codec_type == AVMEDIA_TYPE_AUDIO {
                // For DASH audio, create a Cluster per cluster_time_limit.
                cluster_time > self.cluster_time_limit_ms
            } else {
                false
            };
            if start_new_cluster {
                self.flush_cluster(io)?;
            }
        }
        // matroskaenc buffers one audio packet so the packet containing a
        // video keyframe timecode lands in the same cluster; the cached
        // packet is written when the next one arrives (and by the trailer).
        if self.dash && codec_type == AVMEDIA_TYPE_AUDIO {
            if let Some(cached) = self.cur_audio_pkt.take() {
                self.write_one(io, &cached)?;
            }
            if pkt.size() > 0 {
                self.cur_audio_pkt = Some(pkt.clone());
            }
            Ok(())
        } else {
            self.write_one(io, pkt)
        }
    }

    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if let Some(cached) = self.cur_audio_pkt.take() {
            self.write_one(io, &cached)?;
        }
        self.flush_cluster(io)?;
        // mkv_write_trailer() writes chapters that appeared after the
        // header; mkv_write_chapters() is a no-op once written.
        let chapters_pos = io.avio_tell() as usize;
        let mut chapters = Vec::new();
        if self.write_chapters(ctx, &mut chapters)? {
            self.chapters_pos = chapters_pos;
            io.avio_write(&chapters)?;
        }
        // mkv_write_trailer(): patch the per-track DURATION SimpleTags into
        // the reserved slots (applied by `finish_buffer`, AvioWrite has no
        // seek).
        self.patch_track_durations(ctx);
        io.avio_flush()
    }
}

/// In-memory finish helper: patches SeekHead positions + Duration into a
/// completed mux buffer (used by CLI/tests with MemoryIo).
pub fn patch_seekhead(buf: &mut [u8], info_pos: usize, tracks_pos: usize, cues_pos: usize, duration_ms: f64) {
    patch_seekhead_entries(buf, info_pos, tracks_pos, 0, 0, 0, cues_pos, duration_ms);
}

#[allow(clippy::too_many_arguments)]
fn patch_seekhead_entries(
    buf: &mut [u8],
    info_pos: usize,
    tracks_pos: usize,
    chapters_pos: usize,
    attachments_pos: usize,
    tags_pos: usize,
    cues_pos: usize,
    duration_ms: f64,
) {
    // Find SeekHead element: rebuild its content in place if fits the reserved space.
    // SeekHead entries: SeekID (bytes of target ID) + SeekPosition (segment-relative).
    // Segment data starts after Segment header (unknown size 1 byte at segment_pos+4).
    // Our header layout: EBML hdr (variable) then Segment id(4)+0xFF. Segment-relative pos = abs_pos - (segment_pos+5).
    let seg_data_start = find_segment_data_start(buf).unwrap_or(0);
    let mut entries = ElemWriter::new();
    let mut seek = ElemWriter::new();
    let entry = |seek: &mut ElemWriter, id_bytes: &[u8], abs_pos: usize| {
        let rel = (abs_pos - seg_data_start) as u64;
        let mut e = ElemWriter::new();
        e.bytes_elem(0x53AB, id_bytes);
        e.uint_elem(0x53AC, rel);
        seek.master(0x4DBB, &e.buf);
    };
    entry(&mut seek, &ID_INFO.to_be_bytes(), info_pos);
    if tracks_pos > 0 {
        entry(&mut seek, &ID_TRACKS.to_be_bytes(), tracks_pos);
    }
    if chapters_pos > 0 {
        entry(&mut seek, &ID_CHAPTERS.to_be_bytes(), chapters_pos);
    }
    if attachments_pos > 0 {
        entry(&mut seek, &ID_ATTACHMENTS.to_be_bytes(), attachments_pos);
    }
    if tags_pos > 0 {
        entry(&mut seek, &ID_TAGS.to_be_bytes(), tags_pos);
    }
    if cues_pos > 0 {
        entry(&mut seek, &ID_CUES.to_be_bytes(), cues_pos);
    }
    let _ = &mut entries;
    // locate SeekHead id in buf
    if let Some(sp) = find_id(buf, ID_SEEKHEAD) {
        // overwrite content after header (id + size vint) with seek.buf padded by Void (0xEC + size...)
        let (sz, szn) = match crate::ebml::read_size(buf, sp + 4) {
            Ok(v) => v,
            Err(_) => return,
        };
        let content_start = sp + 4 + szn;
        let cap = if sz < 0 { seek.buf.len() } else { sz as usize };
        let n = seek.buf.len().min(cap);
        buf[content_start..content_start + n].copy_from_slice(&seek.buf[..n]);
        // fill remainder with Void elements (0xEC + size-1 zeros... simplest zeros are invalid EBML; write single Void covering rest if fits)
        if cap > n + 2 {
            buf[content_start + n] = 0xEC;
            // size of void payload = cap-n-2 encoded minimal
            let mut tmp = Vec::new();
            write_size_min(&mut tmp, (cap - n - 2) as u64);
            // ensure total fits
            if tmp.len() < cap - n {
                buf[content_start + n + 1..content_start + n + 1 + tmp.len()].copy_from_slice(&tmp);
                for b in &mut buf[content_start + n + 1 + tmp.len()..content_start + cap] {
                    *b = 0;
                }
            }
        }
    }
    // Duration patch: find ID_DURATION 0x4489 float64 and rewrite
    if let Some(dp) = find_id(buf, ID_DURATION) {
        if let Ok((sz, szn)) = crate::ebml::read_size(buf, dp + 2) {
            if sz == 8 {
                let ds = dp + 2 + szn;
                if ds + 8 <= buf.len() {
                    buf[ds..ds + 8].copy_from_slice(&duration_ms.to_bits().to_be_bytes());
                }
            }
        }
    }
}

fn find_segment_data_start(buf: &[u8]) -> Option<usize> {
    let p = find_id(buf, ID_SEGMENT)?;
    let (_sz, szn) = crate::ebml::read_size(buf, p + 4).ok()?;
    Some(p + 4 + szn)
}

fn find_id(buf: &[u8], id: u32) -> Option<usize> {
    let bytes = id.to_be_bytes();
    // strip leading zero bytes for short ids
    let mut start = 0;
    while start < bytes.len() - 1 && bytes[start] == 0 {
        start += 1;
    }
    let pat = &bytes[start..];
    buf.windows(pat.len()).position(|w| w == pat)
}

/// Finish muxing into a byte buffer with Cues appended + SeekHead/Duration patching.
/// `mux` must have written header+packets via MemoryIo.
pub fn finish_buffer(buf: &mut Vec<u8>, mux: &MatroskaMuxer, duration_ms: f64) {
    // append Cues if any
    let cues_pos = if mux.cues.is_empty() {
        0
    } else {
        let pos = buf.len();
        let mut cues = ElemWriter::new();
        // mkv_assemble_cues(): entries with the exact same timestamp share
        // one CuePoint; a track appears at most once per CuePoint (the
        // subtitle exception is not modelled).
        let mut i = 0usize;
        while i < mux.cues.len() {
            let pts = mux.cues[i].0;
            let mut point = ElemWriter::new();
            point.uint_elem(0xB3, pts as u64);
            let mut seen_tracks: Vec<i64> = Vec::new();
            while i < mux.cues.len() && mux.cues[i].0 == pts {
                let (_tc, track, cluster_pos) = mux.cues[i];
                i += 1;
                if seen_tracks.contains(&track) {
                    continue;
                }
                seen_tracks.push(track);
                let mut pos_el = ElemWriter::new();
                pos_el.uint_elem(0xF7, track as u64);
                pos_el.uint_elem(0xF1, cluster_pos as u64);
                point.master(0xB7, &pos_el.buf);
            }
            cues.master(0xBB, &point.buf);
        }
        let mut w = ElemWriter::new();
        w.master(ID_CUES, &cues.buf);
        buf.extend_from_slice(&w.buf);
        pos
    };
    patch_seekhead_entries(
        buf,
        mux.info_pos,
        mux.tracks_pos,
        mux.chapters_pos,
        mux.attachments_pos,
        mux.tags_pos,
        cues_pos,
        duration_ms,
    );
    // DURATION SimpleTags collected by the trailer (mkv_write_trailer seeks
    // back into the Tags buffer upstream; the buffer is patched here).
    for (abs, patch) in &mux.duration_patches {
        if abs + patch.len() <= buf.len() {
            buf[*abs..*abs + patch.len()].copy_from_slice(patch);
        }
    }
    let _ = MemoryIo::new_writable();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::MatroskaDemuxer;
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_util::{AVBuffer, AVFrame};

    #[test]
    fn simpletag_uppercases_and_splits_language() {
        // mkv_write_simpletag("comment-en", "hello"):
        // SimpleTag(0x67C8) { TagName(0x45A3) "COMMENT",
        //                     TagLanguage(0x447A) "eng",
        //                     TagString(0x4487) "hello" }
        let mut w = ElemWriter::new();
        MatroskaMuxer::write_simpletag(&mut w, "comment-en", "hello");
        let mut expected = vec![0x67, 0xC8, 0x98, 0x45, 0xA3, 0x87];
        expected.extend_from_slice(b"COMMENT");
        expected.extend_from_slice(&[0x44, 0x7A, 0x83]);
        expected.extend_from_slice(b"eng");
        expected.extend_from_slice(&[0x44, 0x87, 0x85]);
        expected.extend_from_slice(b"hello");
        assert_eq!(w.buf, expected);

        // An unknown suffix is not a language: the whole key is uppercased
        // (and spaces become '_'), so TagName is "MY_TAG-ZZ" (9 bytes) and
        // the SimpleTag content is 12 + 4 = 16 bytes.
        let mut w = ElemWriter::new();
        MatroskaMuxer::write_simpletag(&mut w, "my tag-zz", "v");
        assert_eq!(&w.buf[..8], &[0x67, 0xC8, 0x90, 0x45, 0xA3, 0x89, b'M', b'Y']);
        assert!(w.buf.windows(9).any(|s| s == b"MY_TAG-ZZ"));
    }

    #[test]
    fn tag_name_filter() {
        assert!(!MatroskaMuxer::check_tag_name("title", 0));
        assert!(!MatroskaMuxer::check_tag_name("TITLE", 0));
        assert!(!MatroskaMuxer::check_tag_name("creation_time", 0));
        assert!(!MatroskaMuxer::check_tag_name("encoding_tool", 0));
        assert!(!MatroskaMuxer::check_tag_name("duration", 0));
        assert!(MatroskaMuxer::check_tag_name("language", 0));
        assert!(!MatroskaMuxer::check_tag_name("language", ID_TAGTARGETS_TRACKUID));
        assert!(MatroskaMuxer::check_tag_name("comment", ID_TAGTARGETS_TRACKUID));
        assert!(!MatroskaMuxer::check_tag_name("filename", ID_TAGTARGETS_ATTACHUID));
        assert!(!MatroskaMuxer::check_tag_name("mimetype", ID_TAGTARGETS_ATTACHUID));
        assert!(MatroskaMuxer::check_tag_name("comment", ID_TAGTARGETS_ATTACHUID));
    }

    #[test]
    fn void_element_widths() {
        // put_ebml_void(): 1-byte size below 10 bytes, 8-byte size otherwise.
        let mut v = Vec::new();
        put_ebml_void(&mut v, 2);
        assert_eq!(v, vec![0xEC, 0x80]);
        let mut v = Vec::new();
        put_ebml_void(&mut v, 36);
        assert_eq!(v.len(), 36);
        // 8-byte size of the 27-byte payload: 0x010000000000001B.
        assert_eq!(v[0], 0xEC);
        assert_eq!(v[1], 0x01);
        assert_eq!(v[8], 0x1B);
        assert!(v[9..].iter().all(|&b| b == 0));
    }

    #[test]
    fn mux_demux_roundtrip_av() {
        let mut io = MemoryIo::new_writable();
        let mut mux = MatroskaMuxer::new();
        let mut ctx = AVFormatContext::new("out.mkv");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
            st.codecpar.width = 4;
            st.codecpar.height = 4;
            st.time_base = AVRational::new(1, 10);
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
            st.time_base = AVRational::new(1, 8000);
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        // video packet pts 0 (tb 1/10 -> 0ms), audio pts 400 (50ms@8000? 400/8000=50ms)
        let mut vp = AVPacket::new(&vec![16u8; 24]);
        vp.stream_index = 0;
        vp.pts = 0;
        vp.time_base = AVRational::new(1, 10);
        vp.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut io, &vp).unwrap();
        let mut ap = AVPacket::new(&vec![0u8; 800]);
        ap.stream_index = 1;
        ap.pts = 400;
        ap.time_base = AVRational::new(1, 8000);
        ap.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut io, &ap).unwrap();
        let mut vp2 = AVPacket::new(&vec![200u8; 24]);
        vp2.stream_index = 0;
        vp2.pts = 1;
        vp2.time_base = AVRational::new(1, 10);
        vp2.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut io, &vp2).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        finish_buffer(&mut bytes, &mux, 100.0);
        // demux back
        let mut demux = MatroskaDemuxer::new();
        let mut dctx = AVFormatContext::new("out.mkv");
        let mut rio = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut dctx, &mut rio).unwrap();
        assert_eq!(dctx.streams.len(), 2);
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        assert_eq!(dctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(dctx.streams[1].codecpar.sample_rate, 8000);
        let mut n = 0;
        loop {
            match demux.read_packet(&mut dctx, &mut rio) {
                Ok(p) => {
                    n += 1;
                    let _ = p;
                }
                Err(e) => {
                    assert_eq!(e, rustmpeg_util::AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(n, 3);
        let _ = AVFrame::new();
        let _ = AVBuffer::new(0);
    }

    fn params(codec_id: i32) -> rustmpeg_codec_core::codec_par::AVCodecParameters {
        let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::default();
        par.codec_id = codec_id;
        par
    }

    #[test]
    fn codecprivate_native_passthrough() {
        let mut par = params(AV_CODEC_ID_H264);
        // An existing avcC record is passed through by ff_isom_write_avcc.
        let avcc = [1u8, 0x64, 0, 0x1E, 0xFF, 0xE1, 0, 2, 0x67, 0x64, 1, 0, 4, 0x68];
        par.extradata = avcc.to_vec();
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par).unwrap(),
            avcc.to_vec()
        );

        let mut par = params(AV_CODEC_ID_AAC);
        par.extradata = vec![0x12, 0x10];
        assert_eq!(MatroskaMuxer::assemble_codecprivate(&par).unwrap(), vec![0x12, 0x10]);

        // TTA extradata is intentionally not written.
        let mut par = params(AV_CODEC_ID_TTA);
        par.extradata = vec![1, 2, 3];
        assert!(MatroskaMuxer::assemble_codecprivate(&par).unwrap().is_empty());
    }

    #[test]
    fn codecprivate_wavpack_and_alac() {
        let mut par = params(AV_CODEC_ID_WAVPACK);
        par.extradata = vec![0x10, 0x04];
        assert_eq!(MatroskaMuxer::assemble_codecprivate(&par).unwrap(), vec![0x10, 0x04]);
        par.extradata.clear();
        assert_eq!(MatroskaMuxer::assemble_codecprivate(&par).unwrap(), vec![0x10, 0x04]);

        // ALAC: the 12-byte QuickTime atom fields are stripped.
        let mut par = params(AV_CODEC_ID_ALAC);
        let mut atom = Vec::new();
        atom.extend_from_slice(&36u32.to_be_bytes());
        atom.extend_from_slice(b"alac");
        atom.extend_from_slice(&0u32.to_be_bytes());
        atom.extend_from_slice(&[9u8; 24]);
        par.extradata = atom;
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par).unwrap(),
            vec![9u8; 24]
        );
        // Too short: EINVAL-style error.
        let mut par = params(AV_CODEC_ID_ALAC);
        par.extradata = vec![0; 35];
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn codecprivate_flac_and_xiph() {
        // FLAC: fLaC + STREAMINFO block header + 34-byte STREAMINFO.
        let mut par = params(AV_CODEC_ID_FLAC);
        par.extradata = (0..34u8).collect();
        let out = MatroskaMuxer::assemble_codecprivate(&par).unwrap();
        assert_eq!(&out[..4], b"fLaC");
        assert_eq!(&out[4..8], &[0x80, 0x00, 0x00, 0x22]);
        assert_eq!(&out[8..], &par.extradata[..]);
        assert_eq!(out.len(), 8 + 34);

        // Vorbis extradata in the 0x02-lacing form: 3 headers 1/2/3 bytes.
        let mut par = params(AV_CODEC_ID_VORBIS);
        par.extradata = vec![2, 1, 2, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xEF];
        let out = MatroskaMuxer::assemble_codecprivate(&par).unwrap();
        // 2 packets - 1, then xiph sizes 1 and 2, then the three headers.
        assert_eq!(out, vec![2, 1, 2, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xEF]);
        // Corrupt extradata: error.
        par.extradata = vec![0xFF];
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn codecprivate_arabic_caption() {
        let mut par = params(AV_CODEC_ID_ARIB_CAPTION);
        par.profile = rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_A;
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par).unwrap(),
            vec![0x30, 0x00, 0x08]
        );
        par.profile = rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_C;
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par).unwrap(),
            vec![0x87, 0x00, 0x12]
        );
        par.profile = -99;
        assert_eq!(
            MatroskaMuxer::assemble_codecprivate(&par),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn track_entry_writes_codecprivate_and_flags() {
        let mut io = MemoryIo::new_writable();
        let mut mux = MatroskaMuxer::new();
        let mut ctx = AVFormatContext::new("out.mkv");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_AAC;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.sample_rate = 48000;
            st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
            st.codecpar.extradata = vec![0x12, 0x10];
            st.codecpar.initial_padding = 1024;
            st.disposition = rustmpeg_format_core::context::disposition::FORCED;
            st.time_base = AVRational::new(1, 1000);
        }
        mux.write_header(&mut ctx, &mut io).expect("header");
        mux.write_trailer(&mut ctx, &mut io).expect("trailer");
        let bytes = io.into_bytes();
        // CodecPrivate id 0x63A2 followed by size 2 and the AAC config.
        assert!(bytes.windows(5).any(|w| w == [0x63, 0xA2, 0x82, 0x12, 0x10]));
        // TrackFlagForced 0x55AA = 1.
        assert!(bytes.windows(5).any(|w| w == [0x55, 0xAA, 0x81, 0x01, 0x00])
            || bytes.windows(4).any(|w| w == [0x55, 0xAA, 0x81, 0x01]));
        // CodecDelay 0x56AA: 1024/48000 s = 21.333 ms -> 21333333 ns.
        assert!(bytes.windows(7).any(|w| w == [0x56, 0xAA, 0x84, 0x01, 0x45, 0x85, 0x55]));
        // Demux roundtrip: initial padding and forced disposition.
        let mut demux = MatroskaDemuxer::new();
        let mut dctx = AVFormatContext::new("out.mkv");
        let mut rio = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut dctx, &mut rio).expect("demux header");
        assert_eq!(dctx.streams[0].codecpar.initial_padding, 1024);
        assert_eq!(
            dctx.streams[0].disposition & rustmpeg_format_core::context::disposition::FORCED,
            rustmpeg_format_core::context::disposition::FORCED
        );
        assert_eq!(dctx.streams[0].codecpar.extradata, vec![0x12, 0x10]);
    }

    #[test]
    fn codecprivate_vfw_and_acm_assembly() {
        // msvideo1 is not in ff_mkv_codec_tags: mkv_assemble_codecprivate
        // takes the VFW branch and writes a 40-byte BITMAPINFOHEADER.
        let mut par = params(AV_CODEC_ID_MSVIDEO1);
        par.codec_type = AVMEDIA_TYPE_VIDEO;
        par.width = 64;
        par.height = 48;
        par.bits_per_coded_sample = 16;
        par.codec_tag = 0;
        let out = MatroskaMuxer::mkv_assemble_codecprivate(&mut par, false, false, false).unwrap();
        assert_eq!(par.codec_tag, u32::from_le_bytes(*b"MSVC"));
        assert_eq!(out.len(), 40);
        assert_eq!(&out[..4], &40u32.to_le_bytes());
        assert_eq!(
            &out[16..20],
            &u32::from_le_bytes(*b"MSVC").to_le_bytes()
        );

        // A video codec with no BMP tag is rejected with EINVAL.
        let mut par = params(AV_CODEC_ID_NONE);
        par.codec_type = AVMEDIA_TYPE_VIDEO;
        assert_eq!(
            MatroskaMuxer::mkv_assemble_codecprivate(&mut par, false, false, false),
            Err(averror(EINVAL))
        );

        // wmav2 takes the ACM branch with FORCE_WAVEFORMATEX.
        let mut par = params(AV_CODEC_ID_WMAV2);
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.sample_rate = 44100;
        par.ch_layout = ChannelLayout { mask: 0, nb_channels: 2 };
        par.block_align = 743;
        par.bit_rate = 128_000;
        par.bits_per_coded_sample = 16;
        par.extradata = vec![0u8; 10];
        let out = MatroskaMuxer::mkv_assemble_codecprivate(&mut par, false, false, false).unwrap();
        assert_eq!(par.codec_tag, 0x0161);
        assert_eq!(out.len(), 18 + 10);
        assert_eq!(&out[0..2], &0x0161u16.to_le_bytes());
        assert_eq!(&out[16..18], &10u16.to_le_bytes());

        // An audio codec with no WAV tag is rejected with EINVAL.
        let mut par = params(AV_CODEC_ID_NONE);
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        assert_eq!(
            MatroskaMuxer::mkv_assemble_codecprivate(&mut par, false, false, false),
            Err(averror(EINVAL))
        );

        // The QuickTime path prepends a 0x5a-byte record with a big-endian
        // size and the little-endian fourcc.
        let mut par = params(AV_CODEC_ID_SVQ1);
        par.codec_type = AVMEDIA_TYPE_VIDEO;
        par.codec_tag = 0;
        let out = MatroskaMuxer::mkv_assemble_codecprivate(&mut par, false, true, false).unwrap();
        assert_eq!(out.len(), 0x5a);
        assert_eq!(&out[0..4], &0x5au32.to_be_bytes());
        assert_eq!(&out[4..8], b"SVQ1");
        assert!(out[8..].iter().all(|&b| b == 0));
    }
}
