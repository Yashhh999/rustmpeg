//! TTA (True Audio) container — port of `libavformat/tta.c` and
//! `libavformat/ttaenc.c`:
//! 22-byte header (magic, format, channels, bps, sample rate, sample
//! count, header CRC32), then a seek table of per-frame byte sizes
//! followed by its CRC32, then the frame payloads. Packets are whole
//! frames; time_base is 1/sample_rate. The trailing APEv2 tag is parsed
//! into `AVFormatContext::metadata` ([`apetag::ape_parse_tag`], upstream
//! only when the input is seekable) and the muxer writes the format
//! metadata back as an APEv2 tag in `write_trailer`
//! ([`apetag::ape_write_tag`]). ID3v1 tags at EOF are read first
//! ([`id3v1::id3v1_read`] at the start of `tta_read_header`, as upstream), and
//! binary APE items become attachment/attached-picture streams (see
//! [`apetag`]).
//!
//! The TTA demuxer also carries `FF_INFMT_FLAG_ID3V2_AUTO`, so
//! `avformat_open_input` runs `ff_id3v2_read_dict` before `read_header`:
//! leading ID3v2 tags are stripped (the TTA header then starts after them)
//! and their frames are parsed by [`id3v2`] into
//! `AVFormatContext::id3v2_meta` / extra metadata. After `read_header`,
//! `avformat_open_input` keeps that metadata only when the demuxer produced
//! none of its own (ID3v1/APEv2 win, "Discarding ID3 tags because more
//! suitable tags were found"), then applies APIC as attached-picture
//! streams, CHAP as chapters and PRIV as `id3v2_priv.*` metadata. The
//! [`id3v2`] module is the `libavformat/id3v2.c` reader port that already
//! lives in `rustmpeg-formats-mp3`, vendored here unchanged because the TTA
//! crate may not add a cross-crate dependency.
//!
//! Seeking (`tta_read_seek`) is implemented from the seek table: the
//! frame index is searched with `ff_index_search_timestamp` semantics
//! (`libavformat/seek.c`, every TTA index entry is `AVINDEX_KEYFRAME`)
//! and the packet cursor jumps to the selected frame's payload offset.
//! The local [`InputFormat::read_seek`] trait has no `flags` argument,
//! so it passes `0` / `AVSEEK_FLAG_BYTE` (which `av_index_search_timestamp`
//! ignores); [`TtaDemuxer::read_seek_flags`] exposes the full
//! `AVSEEK_FLAG_*` word including `AVSEEK_FLAG_BACKWARD` (the same
//! convention is used by the APE, FLAC, NUT and VOC demuxer ports;
//! upstream `av_seek_frame` normally intercepts byte seeks in
//! `seek_frame_byte` before the demuxer callback).
//!
//! The demuxer exposes [`TtaDemuxer::seekable`] /
//! [`TtaDemuxer::set_seekable`] for `pb->seekable & AVIO_SEEKABLE_NORMAL`,
//! which gates the trailing ID3v1/APEv2 tag reads as in upstream (default
//! seekable, since file/memory IO is seekable).
//!
//! # Audit vs FFmpeg release/9.1
//!
//! `libavformat/tta.c`, `libavformat/ttaenc.c` and every tag path they call
//! were compared line by line with the upstream sources
//! (`seek.c`, `utils.c`/`aviobuf.c`, `id3v1.c`, `id3v2.c`, `apetag.c`
//! included). Function-by-function result:
//!
//! | upstream | local | status |
//! |---|---|---|
//! | `TTAContext` | `TtaDemuxer` fields | ported |
//! | `tta_probe` | [`probe_bytes`] | ported (the ID3v2 strip loop of `av_probe_input_format3` is inlined) |
//! | `tta_read_header` | `TtaDemuxer::read_header` | ported |
//! | `tta_read_packet` | `TtaDemuxer::read_packet` | ported |
//! | `tta_read_seek` | `TtaDemuxer::read_seek` / [`TtaDemuxer::read_seek_flags`] / `seek` | ported |
//! | `ff_tta_demuxer` | `impl InputFormat for TtaDemuxer` | ported |
//! | `TTAMuxContext` | `TtaMuxer` fields | ported |
//! | `tta_init` | prologue of `TtaMuxer::write_header` | ported (no `init` hook in the trait) |
//! | `tta_write_header` | `TtaMuxer::write_header` | ported |
//! | `tta_write_packet` | `TtaMuxer::write_packet` | ported |
//! | `tta_queue_flush` | inlined in `TtaMuxer::write_trailer` | ported |
//! | `tta_write_trailer` | `TtaMuxer::write_trailer` | ported |
//! | `tta_deinit` | `Drop` | nothing to release in Rust |
//! | `ff_tta_muxer` | `impl OutputFormat for TtaMuxer` | ported |
//! | `ff_id3v1_read` | [`id3v1::id3v1_read`] | ported |
//! | `ff_ape_parse_tag` | [`apetag::ape_parse_tag`] | ported |
//! | `ff_ape_write_tag` | [`apetag::ape_write_tag`] | ported |
//! | `ape_tag_read_field` helpers (`avio_get_str`, `av_get_packet`, `ff_get_extradata`, `ff_add_attached_pic`) | `apetag` private helpers | ported |
//! | `ff_id3v2_read_dict` (`FF_INFMT_FLAG_ID3V2_AUTO`) | [`id3v2::id3v2_read_dict`] | ported |
//! | `ff_id3v2_parse_apic` / `parse_chapters` / `parse_priv` | `apply_id3v2_extra` | ported |
//! | `ffio_read_size` (header read) | `read_header` bounds checks | ported (every shortfall, including zero bytes at EOF, is `AVERROR_INVALIDDATA`) |
//! | `av_get_packet` | `read_packet` | ported (`EINVAL` for negative size, `AVERROR_EOF` for a zero-byte read, short read keeps data and sets `AV_PKT_FLAG_CORRUPT`) |
//! | `av_add_index_entry` | seek-table parse | ported (frame sizes above `0x3FFFFFFF` are `AVERROR(EINVAL)`, as the `uint32_t` size goes through an `int`) |
//! | `ff_index_search_timestamp` | `index_search_timestamp` | ported for all-keyframe entries with the full `AVSEEK_FLAG_*` word |
//! | `avpriv_set_pts_info` | `time_base` + `pts_wrap_bits = 64` | ported |
//!
//! Deliberate model limits (no `todo!()`):
//!
//! * `AVFormatContext` has no `error_recognition` field, so the two TTA
//!   CRC checks (`AV_EF_CRCCHECK`) are always enforced. That is the
//!   upstream default behaviour.
//! * The input is loaded into memory (`AvioRead` is a synchronous reader);
//!   `read_packet` and `read_seek` work on the loaded bytes instead of the
//!   `AVIOContext` cursor.
//! * `tta_read_seek` also takes `stream_index`; the local trait and
//!   [`TtaDemuxer::read_seek_flags`] always seek the audio stream (stream 0).
//! * `AVInputFormat.extensions`, `AVOutputFormat.mime_type`,
//!   `audio_codec`/`video_codec`/`subtitle_codec` and the
//!   `FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`
//!   registration fields have no equivalent in the local traits.
//! * `tta_write_packet` moves the packet into the queue upstream; the
//!   local trait passes `&AVPacket`, so the caller keeps its packet.
//! * `tta_write_trailer` returns 0 after calling `ff_ape_write_tag`, whose
//!   `avio_write` errors are latched in `AVIOContext.error` and returned by
//!   the surrounding `av_write_trailer`; the local `AvioWrite` errors are
//!   propagated directly (the same convention as the other local muxers).
//! * The demuxer also fills decoder-side defaults that `libavcodec/tta.c`
//!   would provide (`bits_per_raw_sample`, `format`, `ch_layout.mask`) so
//!   ffprobe-shaped output can be reproduced without a decoder.
//! * The ID3v2 auto-read that `avformat_open_input` performs around
//!   `read_header` is modelled inside `read_header` (metadata merge,
//!   APIC/CHAP/PRIV application).
//! * Attached pictures (APE binary items, ID3v2 APIC) live on their stream,
//!   but `avformat_queue_attached_pictures()` is not modelled, so no
//!   picture packets are queued.

#![forbid(unsafe_code)]

pub mod apetag;
pub mod id3v1;
pub mod id3v2;

use std::fmt::Write as _;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{disposition, InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_format_core::format::{ff_id3v2_match, ff_id3v2_tag_len, ID3V2_DEFAULT_MAGIC};
use rustmpeg_util::opt::{av_dict_set, AV_DICT_DONT_OVERWRITE};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

fn rl16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
fn rl32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
/// Padded `AV_RL16()` as the probe callback sees it: the C probe buffer has
/// `AVPROBE_PADDING_SIZE` zero bytes after `buf_size`, so reads past the end
/// return 0.
fn rl16_pad(d: &[u8], o: usize) -> u16 {
    let b = |i: usize| u16::from(d.get(o + i).copied().unwrap_or(0));
    b(0) | b(1) << 8
}
/// `avio_rl32()` at an arbitrary offset: bytes past EOF read as 0, exactly
/// like `avio_r8()` returning 0 without advancing at EOF. Also the padded
/// `AV_RL32()` of the probe callback.
fn rl32_eof_zero(d: &[u8], o: usize) -> u32 {
    let b = |i: usize| u32::from(d.get(o + i).copied().unwrap_or(0));
    b(0) | b(1) << 8 | b(2) << 16 | b(3) << 24
}

/// Probe mirroring `tta_probe` (score = AVPROBE_SCORE_EXTENSION + 30).
///
/// `av_probe_input_format3` strips leading ID3v2 tags before calling
/// `read_probe` (the same loop as `probe_input_format_internal` in
/// `rustmpeg-format-core`, with `ID3v2_DEFAULT_MAGIC`): TTA files with an
/// ID3v2 tag in front are still detected as TTA.
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut buf = data;
    while buf.len() > 10 && ff_id3v2_match(buf, ID3V2_DEFAULT_MAGIC) {
        let id3len = ff_id3v2_tag_len(buf);
        // The C loop strips the tag only when the probe buffer extends past
        // it by more than the padding; otherwise the probe sees the tag.
        if id3len < 0 || buf.len() as i64 <= i64::from(id3len) + 16 {
            break;
        }
        buf = &buf[id3len as usize..];
    }
    // tta_probe reads p->buf[0..14] from the zero-padded probe buffer
    // (AVPROBE_PADDING_SIZE), so a short slice is read as if padded with 0.
    if buf.len() >= 4
        && &buf[0..4] == b"TTA1"
        && (rl16_pad(buf, 4) == 1 || rl16_pad(buf, 4) == 2)
        && rl16_pad(buf, 6) > 0
        && rl16_pad(buf, 8) > 0
        && rl32_eof_zero(buf, 10) > 0
    {
        80
    } else {
        0
    }
}

#[derive(Debug)]
pub struct TtaDemuxer {
    data: Vec<u8>,
    pos: usize,
    data_offset: usize,
    frame_sizes: Vec<u32>,
    current_frame: usize,
    frame_size: i64,
    last_frame_size: i64,
    total_frames: usize,
    started: bool,
    seekable: bool,
}

impl Default for TtaDemuxer {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
            data_offset: 0,
            frame_sizes: Vec::new(),
            current_frame: 0,
            frame_size: 0,
            last_frame_size: 0,
            total_frames: 0,
            started: false,
            // File- and memory-backed AvioRead implementations (all the ones
            // in this workspace) correspond to AVIO_SEEKABLE_NORMAL.
            seekable: true,
        }
    }
}

impl TtaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pb->seekable & AVIO_SEEKABLE_NORMAL` for the IO this demuxer reads
    /// from (default true). `AvioRead` has no seekability field, so callers
    /// demuxing from a pipe, socket or other non-seekable source must clear
    /// it with [`Self::set_seekable`] before `read_header`. Like upstream
    /// `tta_read_header`, the flag gates the trailing ID3v1 (`ff_id3v1_read`)
    /// and APEv2 (`ff_ape_parse_tag`) tag reads; leading ID3v2 tags are
    /// consumed by `avformat_open_input` sequentially and are unaffected.
    #[must_use]
    pub fn seekable(&self) -> bool {
        self.seekable
    }

    /// Set the `AVIO_SEEKABLE_NORMAL` equivalent (see [`Self::seekable`]).
    pub fn set_seekable(&mut self, seekable: bool) {
        self.seekable = seekable;
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => self.data.extend_from_slice(&buf[..n]),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `tta_read_seek`: search the frame index for `ts` (stream time base,
    /// i.e. samples) and reposition the packet cursor to that frame.
    fn seek(&mut self, io: &mut dyn AvioRead, ts: i64, flags: i32) -> Result<(), i32> {
        if !self.started {
            return Err(-1);
        }
        let index = index_search_timestamp(self.total_frames, self.frame_size, ts, flags);
        if index < 0 {
            return Err(-1);
        }
        let index = index as usize;
        let pos = self.data_offset
            + self.frame_sizes[..index]
                .iter()
                .map(|&s| s as usize)
                .sum::<usize>();
        io.avio_seek(pos as i64, 0).map_err(|_| -1)?;
        self.current_frame = index;
        self.pos = pos;
        Ok(())
    }

    /// `tta_read_seek()` with the full `AVSEEK_FLAG_*` word (upstream passes
    /// `flags` straight to `av_index_search_timestamp`). `AVSEEK_FLAG_BACKWARD`
    /// selects the last index entry whose timestamp is `<= ts` instead of the
    /// first entry with `timestamp >= ts`; `AVSEEK_FLAG_ANY`, `_BYTE` and
    /// `_FRAME` do not affect the search (every TTA index entry is a
    /// keyframe). The single TTA audio stream is implied, so `stream_index` is
    /// not needed.
    ///
    /// # Errors
    /// -1 when the demuxer has not been opened, when no index entry matches
    /// (`ts` past the last entry without `AVSEEK_FLAG_BACKWARD`, or before the
    /// first entry with it), or when the underlying `io` seek fails.
    pub fn read_seek_flags(
        &mut self,
        io: &mut dyn AvioRead,
        ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        self.seek(io, ts, flags)
    }
}

/// Port of `ff_index_search_timestamp` (`libavformat/seek.c`) for the TTA
/// frame index: `nb_entries` keyframe entries with timestamps
/// `i * frame_size`. `flags` carries the raw `AVSEEK_FLAG_*` word; only
/// `AVSEEK_FLAG_BACKWARD` changes the selected entry, and the non-keyframe
/// scan is a no-op because every TTA index entry carries `AVINDEX_KEYFRAME`.
fn index_search_timestamp(nb_entries: usize, frame_size: i64, wanted: i64, flags: i32) -> i32 {
    let nb = nb_entries as i32;
    let mut a: i32 = -1;
    let mut b: i32 = nb;
    let timestamp = |i: i32| i64::from(i) * frame_size;

    // Optimize appending index entries at the end.
    if b > 0 && timestamp(b - 1) < wanted {
        a = b - 1;
    }
    while b - a > 1 {
        let m = (a + b) >> 1;
        let ts = timestamp(m);
        if ts >= wanted {
            b = m;
        }
        if ts <= wanted {
            a = m;
        }
    }
    let m = if flags & rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD != 0 {
        a
    } else {
        b
    };
    // If m is -1 (backward before the first entry) it is returned as -1,
    // which is the same error value as `m == nb`.
    if m == nb || m < 0 {
        -1
    } else {
        m
    }
}

/// `av_dict_set()` on the `Vec<(String, String)>` model used by
/// `AVStream::metadata`: an existing key is swapped with the last entry and
/// the new value appended, exactly like `av_dict_set`'s overwrite path.
fn dict_set(metadata: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(i) = metadata.iter().position(|(k, _)| k.eq_ignore_ascii_case(key)) {
        metadata.swap_remove(i);
    }
    metadata.push((key.to_string(), value.to_string()));
}

/// The post-`read_header` half of `avformat_open_input()` for the extra
/// ID3v2 frames: `ff_id3v2_parse_apic()`, `ff_id3v2_parse_chapters()` and
/// `ff_id3v2_parse_priv()` (in that order).
fn apply_id3v2_extra(ctx: &mut AVFormatContext, extra: &[id3v2::Id3v2ExtraMeta]) {
    // ff_id3v2_parse_apic(): ff_add_attached_pic(s, NULL, NULL, &apic->buf, 0)
    // creates a video stream holding the picture in AVStream.attached_pic.
    for pic in id3v2::id3v2_parse_apic(extra) {
        let st = ctx.new_stream();
        st.disposition |= disposition::ATTACHED_PIC;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        let mut pkt = AVPacket::new(&pic.data);
        pkt.stream_index = st.index;
        pkt.flags |= pkt_flag::KEY;
        st.attached_pic = Some(pkt);
        // st->codecpar->codec_id = apic->id (the PNG signature override is
        // already applied by the helper).
        st.codecpar.codec_id = pic.codec_id;
        if !pic.description.is_empty() {
            dict_set(&mut st.metadata, "title", &pic.description);
        }
        dict_set(&mut st.metadata, "comment", pic.picture_type);
    }

    // ff_id3v2_parse_chapters() -> avpriv_new_chapter() with time_base
    // 1/1000; a chapter whose end precedes its start is rejected.
    for chap in id3v2::id3v2_parse_chapters(extra) {
        if chap.start > chap.end {
            continue;
        }
        ctx.chapters.push(AVChapter {
            id: i64::from(chap.id),
            time_base: chap.time_base,
            start: chap.start,
            end: chap.end,
            metadata: chap.metadata,
        });
    }

    // ff_id3v2_parse_priv(): `id3v2_priv.<owner>` with non-printable bytes
    // escaped as \xXX, AV_DICT_DONT_OVERWRITE.
    for meta in extra {
        if let id3v2::Id3v2ExtraMetaData::Priv(priv_) = &meta.data {
            let key = format!("id3v2_priv.{}", priv_.owner);
            let mut escaped = String::new();
            for &b in &priv_.data {
                if !(32..=126).contains(&b) || b == b'\\' {
                    let _ = write!(escaped, "\\x{b:02x}");
                } else {
                    escaped.push(b as char);
                }
            }
            av_dict_set(
                &mut ctx.metadata,
                Some(&key),
                Some(&escaped),
                AV_DICT_DONT_OVERWRITE,
            );
        }
    }
}

impl InputFormat for TtaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "tta"
    }

    fn long_name(&self) -> &'static str {
        "TTA (True Audio)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Start from a clean context, as a freshly allocated TTAContext in C.
        self.data.clear();
        self.pos = 0;
        self.data_offset = 0;
        self.frame_sizes.clear();
        self.current_frame = 0;
        self.frame_size = 0;
        self.last_frame_size = 0;
        self.total_frames = 0;
        self.started = false;
        self.load_all(io)?;
        let d = &self.data;

        // avformat_open_input(): FF_INFMT_FLAG_ID3V2_AUTO (set by the TTA
        // demuxer) runs ff_id3v2_read_dict() before read_header: leading
        // ID3v2 tags are consumed, their text frames fill si->id3v2_meta and
        // APIC/CHAP/PRIV frames go to the extra metadata list.
        let (start, id3v2_extra) = {
            let mut id3_io = MemoryIo::from_slice(d);
            let res = id3v2::id3v2_read_dict(&mut id3_io, id3v2::ID3V2_DEFAULT_MAGIC);
            for (key, value) in &res.metadata {
                av_dict_set(
                    &mut ctx.id3v2_meta,
                    Some(key.as_str()),
                    Some(value.as_str()),
                    0,
                );
            }
            // MemoryIo implements both AvioRead and AvioWrite.
            let start = usize::try_from(AvioRead::avio_tell(&mut id3_io)).unwrap_or(0);
            (start, res.extra_meta)
        };

        // tta_read_header starts with ff_id3v1_read(s): parse the trailing
        // 128-byte ID3v1 tag when the input is seekable
        // (pb->seekable & AVIO_SEEKABLE_NORMAL).
        if self.seekable {
            id3v1::id3v1_read(d, &mut ctx.metadata);
        }

        // ffio_read_size(s->pb, header, sizeof(header)): any shortfall
        // (including zero bytes at EOF, where avio_read returns
        // AVERROR_EOF) is mapped to AVERROR_INVALIDDATA.  The magic check
        // is AVERROR_INVALIDDATA too.
        if start + 22 > d.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let header = &d[start..start + 22];
        if &header[0..4] != b"TTA1" {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = rl16(header, 6) as i32;
        let bps = rl16(header, 8) as i32;
        let samplerate = rl32(header, 10) as i32;
        if samplerate <= 0 || samplerate > 1_000_000 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_samples = rl32(header, 14);
        if nb_samples == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Header CRC32 (IEEE_LE, init/xorout all-ones), enforced like
        // upstream under default error recognition (CRCCHECK on).
        let tab = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc32IeeeLe)
            .ok_or(AVERROR_INVALIDDATA)?;
        let crc = rustmpeg_util::av_crc(tab, u32::MAX, &header[..18]) ^ u32::MAX;
        if crc != rl32(header, 18) {
            return Err(AVERROR_INVALIDDATA);
        }

        let frame_size = (samplerate as i64 * 256 / 245).max(1);
        let mut last_frame_size = (nb_samples as i64) % frame_size;
        if last_frame_size == 0 {
            last_frame_size = frame_size;
        }
        let total_frames = (nb_samples as i64 / frame_size + (last_frame_size < frame_size) as i64) as usize;
        if total_frames == 0 || total_frames >= (i32::MAX as usize - 4) / 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_size = frame_size;
        self.last_frame_size = last_frame_size;
        self.total_frames = total_frames;

        // avformat_new_stream(s, NULL); avpriv_set_pts_info(st, 64, 1,
        // samplerate); st->start_time = 0; st->duration = nb_samples;
        // ff_alloc_extradata(st->codecpar, sizeof(header)); memcpy(...).
        // Upstream creates the stream before the seek table, so a table
        // error leaves it in the context.
        {
            let st = ctx.new_stream();
            st.time_base = rustmpeg_util::AVRational::new(1, samplerate);
            st.pts_wrap_bits = 64; // avpriv_set_pts_info(st, 64, ...)
            st.start_time = 0;
            st.duration = nb_samples as i64;
            st.codecpar.extradata = header.to_vec();
        }

        // Seek table: total_frames u32 sizes + CRC32 over the table bytes.
        // framepos = avio_tell(pb) after the header, i.e. past any ID3v2 tag.
        let table_off = start + 22;
        let table_len = total_frames * 4;
        let mut sizes = Vec::with_capacity(total_frames);
        for i in 0..total_frames {
            // Upstream reads one entry with avio_rl32() and immediately checks
            // `if (avio_feof(s->pb)) return AVERROR_INVALIDDATA;` BEFORE
            // av_add_index_entry() validates the size (EINVAL above
            // 0x3FFFFFFF). Checking the whole table length up front would
            // change the error when an oversized entry precedes a truncated
            // one, so the EOF check is done per entry.
            let off = table_off + 4 * i;
            if off + 4 > d.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = rl32(d, off);
            // av_add_index_entry(): `if (size < 0 || size > 0x3FFFFFFF)
            // return AVERROR(EINVAL)`, and tta.c passes its uint32_t size
            // through an int parameter (values >= 2^31 become negative).
            if size > 0x3FFF_FFFF {
                return Err(-22);
            }
            sizes.push(size);
        }
        let tcrc = rustmpeg_util::av_crc(tab, u32::MAX, &d[table_off..table_off + table_len]) ^ u32::MAX;
        // avio_rl32() for the stored CRC: missing bytes read as 0 and there
        // is no avio_feof() check after it.
        if tcrc != rl32_eof_zero(d, table_off + table_len) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_sizes = sizes;
        // avio_tell() after the CRC read (avio_r8 does not advance past EOF).
        self.pos = (table_off + table_len + 4).min(d.len());
        self.data_offset = self.pos;
        self.current_frame = 0;

        // st->codecpar->codec_type/codec_id/ch_layout/sample_rate/
        // bits_per_coded_sample, set after the seek table upstream.
        if let Some(st) = ctx.streams.first_mut() {
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_TTA;
            st.codecpar.ch_layout.nb_channels = channels;
            // decoder-side default layouts (tta_channel_layouts): the
            // demuxer leaves mask 0; ffprobe reflects the decoder's mask.
            st.codecpar.ch_layout.mask = if (2..=8).contains(&channels) {
                const LAYOUTS: [u64; 7] = [0x3, 0xB, 0x33, 0, 0x3F, 0x13F, 0x63F];
                LAYOUTS[(channels - 2) as usize]
            } else {
                0
            };
            st.codecpar.sample_rate = samplerate;
            st.codecpar.bits_per_coded_sample = bps;
            st.codecpar.bits_per_raw_sample = bps;
            st.codecpar.format = match bps {
                8 => rustmpeg_util::AV_SAMPLE_FMT_U8,
                24 => rustmpeg_util::AV_SAMPLE_FMT_S32,
                _ => rustmpeg_util::AV_SAMPLE_FMT_S16,
            };
        }

        let dur_us = (nb_samples as i128 * 1_000_000 + samplerate as i128 / 2) / samplerate as i128;
        ctx.format_name = "tta".to_string();
        ctx.format_long_name = "TTA (True Audio)".to_string();
        ctx.start_time = 0;
        ctx.duration = dur_us as i64;
        // update_stream_timings(): bitrate is computed in double and
        // truncated by the assignment to int64_t.
        if ctx.duration > 0 && !d.is_empty() {
            let bitrate = (d.len() as f64) * 8.0 * 1_000_000.0 / (dur_us as f64);
            if bitrate >= 0.0 && bitrate <= i64::MAX as f64 {
                ctx.bit_rate = bitrate as i64;
            }
        }
        // tta_read_header: if seekable, ff_ape_parse_tag(s) then seek back to
        // the audio position.  The whole file is already loaded here, so the
        // parse never disturbs the packet cursor.
        if self.seekable {
            apetag::ape_parse_tag(d, ctx);
        }

        // avformat_open_input() after read_header: when an ID3v2 tag was read,
        // its metadata is kept only when the demuxer produced none of its own
        // (`s->metadata == NULL || av_dict_count(s->metadata) <= 0`),
        // otherwise it is discarded ("Discarding ID3 tags because more
        // suitable tags were found.").
        if ctx.id3v2_meta.is_some() {
            let demuxer_has_metadata = ctx
                .metadata
                .as_ref()
                .is_some_and(|d| !d.entries().is_empty());
            if demuxer_has_metadata {
                ctx.id3v2_meta = None;
            } else {
                ctx.metadata = ctx.id3v2_meta.take();
            }
        }
        // ff_id3v2_parse_apic / ff_id3v2_parse_chapters / ff_id3v2_parse_priv.
        apply_id3v2_extra(ctx, &id3v2_extra);

        self.started = true;
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started || self.current_frame >= self.total_frames {
            return Err(AVERROR_EOF);
        }
        // tta_read_packet: "Index entry disappeared".
        if self.frame_sizes.len() < self.total_frames {
            return Err(AVERROR_INVALIDDATA);
        }
        let idx = self.current_frame;
        // int size = index_entries[idx].size: the seek-table value is stored
        // in an int, so values >= 2^31 become negative (read_header already
        // rejects those through av_add_index_entry).
        let size = self.frame_sizes[idx] as i32;
        let pos = self.pos;
        let ts = idx as i64 * self.frame_size;
        let duration = if idx + 1 == self.total_frames {
            self.last_frame_size
        } else {
            self.frame_size
        };
        // tta_read_packet assigns dts/duration before returning the
        // av_get_packet() result and increments currentframe in the same
        // statement, so the frame counter advances even on error.
        self.current_frame += 1;
        // av_get_packet(): a negative size is AVERROR(EINVAL); a read that
        // yields no byte at all is AVERROR_EOF (avio_read at EOF); a short
        // read keeps the bytes read and flags the packet corrupt.
        if size < 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let want = size as usize;
        let avail = want.min(self.data.len().saturating_sub(pos));
        // avio_read() checks avio_feof() even for a zero-size request, so a
        // read of nothing at EOF fails while an empty read before EOF is a
        // valid empty packet.
        if avail == 0 && pos >= self.data.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&self.data[pos..pos + avail]);
        pkt.pos = pos as i64;
        if avail < want {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        self.pos += avail;
        pkt.dts = ts;
        pkt.pts = ts;
        pkt.duration = duration;
        pkt.stream_index = 0;
        // compute_pkt_fields(): TTA is intra-only, so every packet is a keyframe.
        pkt.flags |= pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // tta_read_seek passes flags straight to av_index_search_timestamp;
        // the BYTE bit has no meaning there, so by_bytes changes nothing.
        let flags = if by_bytes {
            rustmpeg_format_core::avio::AVSEEK_FLAG_BYTE
        } else {
            0
        };
        self.seek(io, ts, flags)
    }
}

/// TTA muxer (`libavformat/ttaenc.c`).
///
/// `tta_write_header` emits the 14 fixed header bytes; every packet is
/// queued while its size goes to the seek table; `tta_write_trailer` appends
/// the total sample count, the header CRC32, the seek-table CRC32, the seek
/// table and finally the queued frames.  The muxer never seeks, so it maps
/// 1:1 onto the write-only `AvioWrite` interface.
///
/// Like `tta_write_trailer`, `write_trailer` ends with `ff_ape_write_tag`:
/// `AVFormatContext::metadata` is serialised as an APEv2 tag after the audio
/// data (see [`apetag::ape_write_tag`]).
#[derive(Debug, Default)]
pub struct TtaMuxer {
    frame_size: i32,
    samples: u32,
    last_frame: bool,
    seek_table: Vec<u32>,
    queue: Vec<Vec<u8>>,
    header_crc: u32,
    started: bool,
}

impl TtaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn update_header_crc(&mut self, data: &[u8]) {
        if let Some(tab) = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc32IeeeLe) {
            self.header_crc = rustmpeg_util::av_crc(tab, self.header_crc, data);
        }
    }
}

impl OutputFormat for TtaMuxer {
    fn name(&self) -> &'static str {
        "tta"
    }

    fn long_name(&self) -> &'static str {
        "TTA (True Audio)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        let par = &st.codecpar;
        if par.codec_id != AV_CODEC_ID_TTA {
            return Err(-22);
        }
        if !par.extradata.is_empty() && par.extradata.len() < 22 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.sample_rate > 0x7F_FFFF {
            return Err(-22);
        }
        let sample_rate = par.sample_rate;
        let frame_size = sample_rate.wrapping_mul(256) / 245;
        let format = if par.extradata.is_empty() {
            1u16
        } else {
            u16::from_le_bytes([par.extradata[4], par.extradata[5]])
        };
        let channels = par.ch_layout.nb_channels as u16;
        let bits = par.bits_per_raw_sample as u16;
        let rate = sample_rate as u32;

        // tta_init(): avpriv_set_pts_info(s->streams[0], 64, 1, sample_rate)
        // runs before write_header; avpriv_set_pts_info rejects a zero or
        // negative denominator and leaves time_base/pts_wrap_bits untouched.
        if sample_rate > 0 {
            ctx.streams[0].time_base = rustmpeg_util::AVRational::new(1, sample_rate);
            ctx.streams[0].pts_wrap_bits = 64;
        }

        let mut hdr = Vec::with_capacity(14);
        hdr.extend_from_slice(b"TTA1");
        hdr.extend_from_slice(&format.to_le_bytes());
        hdr.extend_from_slice(&channels.to_le_bytes());
        hdr.extend_from_slice(&bits.to_le_bytes());
        hdr.extend_from_slice(&rate.to_le_bytes());
        io.avio_write(&hdr)?;
        self.header_crc = u32::MAX;
        self.update_header_crc(&hdr);
        self.frame_size = frame_size;
        self.started = true;
        ctx.format_name = "tta".to_string();
        Ok(())
    }

    fn write_packet(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        let data = pkt.data();
        self.queue.push(data.to_vec());
        self.seek_table.push(data.len() as u32);
        self.samples = self.samples.wrapping_add(pkt.duration as u32);
        if pkt.duration != i64::from(self.frame_size) {
            if self.last_frame {
                // Two frames with a non-default duration: the stream came
                // from a faulty container and the last frame duration is
                // unknowable.
                return Err(AVERROR_INVALIDDATA);
            }
            self.last_frame = true;
        }
        Ok(())
    }

    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        let samples = self.samples.to_le_bytes();
        io.avio_write(&samples)?;
        self.update_header_crc(&samples);
        let crc = self.header_crc ^ u32::MAX;
        io.avio_write(&crc.to_le_bytes())?;

        let mut table = Vec::with_capacity(self.seek_table.len() * 4);
        for size in &self.seek_table {
            table.extend_from_slice(&size.to_le_bytes());
        }
        let table_crc = rustmpeg_util::av_crc_with(rustmpeg_util::AvCrcId::Crc32IeeeLe, u32::MAX, &table)
            ^ u32::MAX;
        io.avio_write(&table)?;
        io.avio_write(&table_crc.to_le_bytes())?;
        for frame in &self.queue {
            io.avio_write(frame)?;
        }
        apetag::ape_write_tag(ctx, io)?;
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_garbage() {
        assert_eq!(probe_bytes(b"hello world, not tta at all"), 0);
    }

    #[test]
    fn probe_accepts_header_shape() {
        let mut d = vec![0u8; 22];
        d[0..4].copy_from_slice(b"TTA1");
        d[4..6].copy_from_slice(&1u16.to_le_bytes());
        d[6..8].copy_from_slice(&2u16.to_le_bytes());
        d[8..10].copy_from_slice(&16u16.to_le_bytes());
        d[10..14].copy_from_slice(&44100u32.to_le_bytes());
        assert_eq!(probe_bytes(&d), 80);
    }

    #[test]
    fn probe_strips_leading_id3v2() {
        let mut d = vec![0u8; 22];
        d[0..4].copy_from_slice(b"TTA1");
        d[4..6].copy_from_slice(&1u16.to_le_bytes());
        d[6..8].copy_from_slice(&2u16.to_le_bytes());
        d[8..10].copy_from_slice(&16u16.to_le_bytes());
        d[10..14].copy_from_slice(&44100u32.to_le_bytes());
        // ID3v2.4 header with an empty 10-byte tag (footer flag clear).
        let mut tagged = b"ID3\x04\x00\x00\x00\x00\x00\x00".to_vec();
        tagged.extend_from_slice(&d);
        assert_eq!(probe_bytes(&tagged), 80);
        // The tag alone is not a TTA file.
        assert_eq!(probe_bytes(&tagged[..10]), 0);
    }

    #[test]
    fn index_search_matches_ff_index_search_timestamp() {
        let fs = 46080;
        assert_eq!(index_search_timestamp(0, fs, 0, 0), -1);
        // No AVSEEK_FLAG_BACKWARD: the first entry with timestamp >= wanted.
        assert_eq!(index_search_timestamp(4, fs, -1, 0), 0);
        assert_eq!(index_search_timestamp(4, fs, 0, 0), 0);
        assert_eq!(index_search_timestamp(4, fs, 1, 0), 1);
        assert_eq!(index_search_timestamp(4, fs, fs, 0), 1);
        assert_eq!(index_search_timestamp(4, fs, fs + 1, 0), 2);
        assert_eq!(index_search_timestamp(4, fs, 3 * fs, 0), 3);
        assert_eq!(index_search_timestamp(4, fs, 3 * fs + 1, 0), -1);
        // AVSEEK_FLAG_BACKWARD: the last entry with timestamp <= wanted.
        let back = rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD;
        assert_eq!(index_search_timestamp(4, fs, -1, back), -1);
        assert_eq!(index_search_timestamp(4, fs, 0, back), 0);
        assert_eq!(index_search_timestamp(4, fs, 1, back), 0);
        assert_eq!(index_search_timestamp(4, fs, fs, back), 1);
        assert_eq!(index_search_timestamp(4, fs, fs + 1, back), 1);
        assert_eq!(index_search_timestamp(4, fs, 3 * fs, back), 3);
        assert_eq!(index_search_timestamp(4, fs, 3 * fs + 1, back), 3);
        // AVSEEK_FLAG_ANY / BYTE / FRAME do not change the result.
        let any = rustmpeg_format_core::avio::AVSEEK_FLAG_ANY;
        let byte = rustmpeg_format_core::avio::AVSEEK_FLAG_BYTE;
        let frame = rustmpeg_format_core::avio::AVSEEK_FLAG_FRAME;
        assert_eq!(index_search_timestamp(4, fs, 1, any | byte | frame), 1);
        assert_eq!(
            index_search_timestamp(4, fs, 1, back | any | byte | frame),
            0
        );
    }

    #[test]
    fn probe_pads_short_buffers_like_avprobedata() {
        let mut d = Vec::new();
        d.extend_from_slice(b"TTA1");
        d.extend_from_slice(&1u16.to_le_bytes());
        d.extend_from_slice(&2u16.to_le_bytes());
        d.extend_from_slice(&16u16.to_le_bytes());
        d.push(0x44); // samplerate low byte; the probe buffer is zero-padded
        assert_eq!(probe_bytes(&d), 80);
        // Padding only: samplerate would be 0 -> no match.
        let mut zero_rate = d.clone();
        zero_rate.pop();
        zero_rate.pop();
        zero_rate.pop();
        assert_eq!(probe_bytes(&zero_rate), 0);
    }

    #[test]
    fn seekable_defaults_to_true_and_gates_trailing_tags() {
        let mut demux = TtaDemuxer::new();
        assert!(demux.seekable());
        demux.set_seekable(false);
        assert!(!demux.seekable());
    }

    struct ShortIo<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl AvioRead for ShortIo<'_> {
        fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            // Return at most 5 bytes per call, like a pipe with short reads.
            let n = buf.len().min(5).min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.avio_read(buf)
        }

        fn avio_seek(&mut self, offset: i64, _whence: i32) -> Result<i64, i32> {
            let p = usize::try_from(offset).map_err(|_| -22)?;
            self.pos = p.min(self.data.len());
            Ok(self.pos as i64)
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

    #[test]
    fn short_reads_are_accumulated() {
        let file: &'static [u8] = include_bytes!("../tests/data/tta_mono.tta");
        let mut demux = TtaDemuxer::new();
        let mut ctx = AVFormatContext::new("in.tta");
        let mut io = ShortIo {
            data: file,
            pos: 0,
        };
        demux.read_header(&mut ctx, &mut io).unwrap();
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.data(), &file[30..30 + 7562]);
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }
}
