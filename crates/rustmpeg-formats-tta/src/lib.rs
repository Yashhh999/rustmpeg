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
//! so `AVSEEK_FLAG_BACKWARD` is not modelled (the common no-flag search
//! is used) and `by_bytes` is ignored exactly as `tta_read_seek` itself
//! ignores the `AVSEEK_FLAG_BYTE` bit when it hands `flags` to
//! `av_index_search_timestamp` (upstream `av_seek_frame` normally
//! intercepts byte seeks in `seek_frame_byte` before the demuxer
//! callback; the same convention is used by the APE demuxer port).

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
    if buf.len() >= 14
        && &buf[0..4] == b"TTA1"
        && (rl16(buf, 4) == 1 || rl16(buf, 4) == 2)
        && rl16(buf, 6) > 0
        && rl16(buf, 8) > 0
        && rl32(buf, 10) > 0
    {
        80
    } else {
        0
    }
}

#[derive(Debug, Default)]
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
}

impl TtaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.data.extend_from_slice(&buf[..n]);
                    if n < buf.len() {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `tta_read_seek`: search the frame index for `ts` (stream time base,
    /// i.e. samples) and reposition the packet cursor to that frame.
    fn seek(&mut self, io: &mut dyn AvioRead, ts: i64) -> Result<(), i32> {
        if !self.started {
            return Err(-1);
        }
        let index = index_search_timestamp(self.total_frames, self.frame_size, ts);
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
}

/// Port of `ff_index_search_timestamp` (`libavformat/seek.c`) for the TTA
/// frame index: `nb_entries` keyframe entries with timestamps
/// `i * frame_size`. `flags` is 0 (neither `AVSEEK_FLAG_BACKWARD` nor
/// `AVSEEK_FLAG_ANY`), which is what `tta_read_seek` gets for an ordinary
/// timestamp seek.
fn index_search_timestamp(nb_entries: usize, frame_size: i64, wanted: i64) -> i32 {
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
    // m = (flags & AVSEEK_FLAG_BACKWARD) ? a : b, and flags has no BACKWARD.
    let m = b;
    // Every TTA index entry carries AVINDEX_KEYFRAME, so the non-keyframe
    // scan is a no-op.
    if m == nb {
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
        // 128-byte ID3v1 tag (when the file is seekable, i.e. always here).
        id3v1::id3v1_read(d, &mut ctx.metadata);

        // ffio_read_size(s->pb, header, sizeof(header)): a short read is
        // AVERROR_EOF; the magic check is AVERROR_INVALIDDATA.
        if start + 22 > d.len() {
            return Err(AVERROR_EOF);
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

        // Seek table: total_frames u32 sizes + CRC32 over the table bytes.
        // framepos = avio_tell(pb) after the header, i.e. past any ID3v2 tag.
        let table_off = start + 22;
        let table_len = total_frames * 4;
        if table_off + table_len + 4 > d.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut sizes = Vec::with_capacity(total_frames);
        for i in 0..total_frames {
            sizes.push(rl32(d, table_off + 4 * i));
        }
        let tcrc = rustmpeg_util::av_crc(tab, u32::MAX, &d[table_off..table_off + table_len]) ^ u32::MAX;
        if tcrc != rl32(d, table_off + table_len) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_sizes = sizes;
        self.pos = table_off + table_len + 4;
        self.data_offset = self.pos;
        self.current_frame = 0;

        let tb = rustmpeg_util::AVRational::new(1, samplerate);
        let dur_us = (nb_samples as i128 * 1_000_000 + samplerate as i128 / 2) / samplerate as i128;
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_TTA;
            st.codecpar.extradata = header.to_vec();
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
            st.time_base = tb;
            st.start_time = 0;
            st.duration = nb_samples as i64;
        }
        ctx.format_name = "tta".to_string();
        ctx.format_long_name = "TTA (True Audio)".to_string();
        ctx.start_time = 0;
        ctx.duration = dur_us as i64;
        if ctx.duration > 0 {
            ctx.bit_rate = (d.len() as i128 * 8 * 1_000_000 / dur_us) as i64;
        }
        // tta_read_header: if seekable, ff_ape_parse_tag(s) then seek back to
        // the audio position.  The whole file is already loaded here, so the
        // parse never disturbs the packet cursor.
        apetag::ape_parse_tag(d, ctx);

        // avformat_open_input() after read_header: the ID3v2 metadata is
        // kept only when the demuxer produced none of its own, otherwise it
        // is discarded ("Discarding ID3 tags because more suitable tags
        // were found.").
        if ctx.metadata.is_none() {
            ctx.metadata = ctx.id3v2_meta.take();
        } else {
            ctx.id3v2_meta = None;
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
        // in an int, so values >= 2^31 become negative.
        let size = self.frame_sizes[idx] as i32;
        let pos = self.pos;
        // av_get_packet(): read up to `size` bytes at the current position.
        // A short read keeps the bytes read and flags the packet corrupt, a
        // zero-byte read returns an empty packet, and a negative size fails
        // with AVERROR(EINVAL).
        let mut pkt = AVPacket::new(&[]);
        pkt.pos = pos as i64;
        if size >= 0 {
            let want = size as usize;
            let avail = want.min(self.data.len().saturating_sub(pos));
            if avail > 0 {
                pkt = AVPacket::new(&self.data[pos..pos + avail]);
                pkt.pos = pos as i64;
                if avail < want {
                    pkt.flags |= pkt_flag::CORRUPT;
                }
            }
            self.pos += avail;
        }
        let ts = idx as i64 * self.frame_size;
        pkt.dts = ts;
        pkt.pts = ts;
        pkt.duration = if idx + 1 == self.total_frames {
            self.last_frame_size
        } else {
            self.frame_size
        };
        pkt.stream_index = 0;
        // compute_pkt_fields(): TTA is intra-only, so every packet is a keyframe.
        pkt.flags |= pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        self.current_frame += 1;
        if size < 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // tta_read_seek passes flags straight to av_index_search_timestamp;
        // the BYTE bit has no meaning there, so by_bytes changes nothing.
        self.seek(io, ts)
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
        let frame_size = par.sample_rate.wrapping_mul(256) / 245;
        let format = if par.extradata.is_empty() {
            1u16
        } else {
            u16::from_le_bytes([par.extradata[4], par.extradata[5]])
        };
        let channels = par.ch_layout.nb_channels as u16;
        let bits = par.bits_per_raw_sample as u16;
        let rate = par.sample_rate as u32;
        let sample_rate = par.sample_rate;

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
        if sample_rate > 0 {
            // avpriv_set_pts_info(s->streams[0], 64, 1, par->sample_rate)
            ctx.streams[0].time_base = rustmpeg_util::AVRational::new(1, sample_rate);
        }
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
        assert_eq!(index_search_timestamp(0, fs, 0), -1);
        // No AVSEEK_FLAG_BACKWARD: the first entry with timestamp >= wanted.
        assert_eq!(index_search_timestamp(4, fs, -1), 0);
        assert_eq!(index_search_timestamp(4, fs, 0), 0);
        assert_eq!(index_search_timestamp(4, fs, 1), 1);
        assert_eq!(index_search_timestamp(4, fs, fs), 1);
        assert_eq!(index_search_timestamp(4, fs, fs + 1), 2);
        assert_eq!(index_search_timestamp(4, fs, 3 * fs), 3);
        assert_eq!(index_search_timestamp(4, fs, 3 * fs + 1), -1);
    }
}
