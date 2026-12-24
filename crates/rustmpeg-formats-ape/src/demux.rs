//! APE (Monkey's Audio) demuxer — port of `libavformat/ape.c` (release/9.1).
//!
//! Frames are turned into packets of the form
//! `[nblocks LE32][skip LE32][frame data]`, exactly what the APE decoder
//! (`rustmpeg-codecs-audio::apedec`) expects. Two user-visible packet fields
//! that upstream fills in later, in `compute_pkt_fields` (libavformat/demux.c),
//! are applied here so direct demuxer output matches the `ffprobe` view:
//! `dts = pts` (non-delayed audio) and `AV_PKT_FLAG_KEY` (intra-only codec).
//! `pkt->pos` is left at -1 like upstream `ape_read_packet`.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APE};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{InputFormat, AVFormatContext, AV_TIME_BASE_Q};
use rustmpeg_format_core::format::{ProbeData, ProbeInputFormat};
use rustmpeg_util::{
    av_rescale_q, mktag, pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AV_NOPTS_VALUE,
};

use crate::ape_tag::{
    ape_parse_tag_with_filenames, ape_tag_fields, ApeBinaryTagFilename,
};
use crate::bytes::ByteReader;

/// Earliest container version understood by ape.c.
pub const APE_MIN_VERSION: i16 = 3800;
/// Latest container version understood by ape.c.
pub const APE_MAX_VERSION: i16 = 3990;
/// `APE_EXTRADATA_SIZE`: file version, compression type, format flags.
pub const APE_EXTRADATA_SIZE: usize = 6;
/// `ff_ape_demuxer.p.extensions` (`AVInputFormat.extensions`).
pub const APE_EXTENSIONS: &str = "ape,apl,mac";

const MAC_FORMAT_FLAG_8_BIT: u16 = 1; // is 8-bit [OBSOLETE]
// Flag 2 (MAC_FORMAT_FLAG_CRC) is obsolete: ape.c parses it but never checks
// a header CRC, so there is nothing to validate here either.
#[allow(dead_code)]
const MAC_FORMAT_FLAG_CRC: u16 = 2;
const MAC_FORMAT_FLAG_HAS_PEAK_LEVEL: u16 = 4; // uint32 nPeakLevel after the header [OBSOLETE]
const MAC_FORMAT_FLAG_24_BIT: u16 = 8; // is 24-bit [OBSOLETE]
const MAC_FORMAT_FLAG_HAS_SEEK_ELEMENTS: u16 = 16; // number of seek elements follows
const MAC_FORMAT_FLAG_CREATE_WAV_HEADER: u16 = 32; // create the wave header on decompression

/// `sizeof(APEFrame)` on the upstream 64-bit target: the limit check
/// `totalframes > UINT_MAX / sizeof(APEFrame)` must use the C size.
const APE_FRAME_C_SIZE: u32 = 32;

/// `[nblocks LE32][skip LE32]` prefix of every APE packet.
const APE_PKT_HEADER_SIZE: usize = 8;

const AVPROBE_SCORE_MAX: i32 = 100;

/// Parsed descriptor + header block (`APEContext` info fields) and the
/// derived layout values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApeHeader {
    // descriptor block
    pub fileversion: i16,
    pub padding1: i16,
    pub descriptorlength: u32,
    pub headerlength: u32,
    pub seektablelength: u32,
    pub wavheaderlength: u32,
    pub audiodatalength: u32,
    pub audiodatalength_high: u32,
    pub wavtaillength: u32,
    pub md5: [u8; 16],
    // header block
    pub compressiontype: u16,
    pub formatflags: u16,
    pub blocksperframe: u32,
    pub finalframeblocks: u32,
    pub totalframes: u32,
    pub bps: u16,
    pub channels: u16,
    pub samplerate: u32,
    // derived
    pub junklength: u32,
    pub firstframe: u32,
    pub totalsamples: u32,
}

/// One entry of the frame table (`APEFrame`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApeFrame {
    pub pos: i64,
    pub size: i64,
    pub nblocks: i32,
    pub skip: i32,
    pub pts: i64,
}

/// `ape_probe`: the `read_probe` callback of `ff_ape_demuxer`, usable with
/// [`ProbeInputFormat`]/[`ProbeData`].
#[must_use]
pub fn ape_probe(pd: &ProbeData<'_>) -> i32 {
    ApeDemuxer::probe_bytes(pd.buf)
}

/// Monkey's Audio demuxer.
#[derive(Debug)]
pub struct ApeDemuxer {
    header: ApeHeader,
    pub(crate) frames: Vec<ApeFrame>,
    currentframe: usize,
    apetag_start: i64,
    tags: Vec<(String, String)>,
    tag_filenames: Vec<ApeBinaryTagFilename>,
    started: bool,
    seekable: bool,
    pub(crate) data_offset: i64,
}

impl Default for ApeDemuxer {
    fn default() -> Self {
        Self {
            header: ApeHeader::default(),
            frames: Vec::new(),
            currentframe: 0,
            apetag_start: 0,
            tags: Vec::new(),
            tag_filenames: Vec::new(),
            started: false,
            // File- and memory-backed AvioRead implementations (all the ones
            // in this workspace) correspond to AVIO_SEEKABLE_NORMAL.
            seekable: true,
            data_offset: 0,
        }
    }
}

impl ApeDemuxer {
    /// `ff_ape_demuxer.p.extensions`.
    pub const EXTENSIONS: &'static str = APE_EXTENSIONS;

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The probe-relevant `AVInputFormat` fields of `ff_ape_demuxer`:
    /// name `"ape"`, extensions `"ape,apl,mac"`, no MIME type, no format
    /// flags and [`ape_probe`] as `read_probe`. The local [`InputFormat`]
    /// trait itself has no metadata fields, so the descriptor exposes them.
    #[must_use]
    pub fn input_format_desc() -> ProbeInputFormat {
        ProbeInputFormat {
            name: "ape",
            extensions: Some(Self::EXTENSIONS),
            mime_type: None,
            flags: 0,
            read_probe: Some(ape_probe),
        }
    }

    /// `pb->seekable & AVIO_SEEKABLE_NORMAL` for the IO this demuxer will
    /// read from.
    ///
    /// `AvioRead` (rustmpeg-format-core) has no seekability field, so the
    /// flag is carried here instead of on the IO: file/memory IO is seekable
    /// (the default), while a caller demuxing from a pipe, socket or
    /// non-seekable HTTP stream must clear it with [`Self::set_seekable`]
    /// before `read_header`. ape.c uses the flag for one thing only: the
    /// trailing APE tag is parsed (and the stream rewound) only when the IO
    /// is seekable.
    #[must_use]
    pub fn seekable(&self) -> bool {
        self.seekable
    }

    /// Set the `AVIO_SEEKABLE_NORMAL` equivalent (see [`Self::seekable`]).
    pub fn set_seekable(&mut self, seekable: bool) {
        self.seekable = seekable;
    }

    /// `ape_probe` on leading bytes: 100 when the magic matches and the
    /// version is supported, 25 for a foreign version, 0 otherwise.
    ///
    /// The C probe reads `AV_RL32(p->buf)` / `AV_RL16(p->buf+4)` from the
    /// zero-padded probe buffer (`AVPROBE_PADDING_SIZE`), so a buffer that
    /// ends after `"MAC "` yields version 0 (score 25), not 0.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 4 || &data[0..4] != b"MAC " {
            return 0;
        }
        let version = i16::from_le_bytes([
            data.get(4).copied().unwrap_or(0),
            data.get(5).copied().unwrap_or(0),
        ]);
        if !(APE_MIN_VERSION..=APE_MAX_VERSION).contains(&version) {
            return AVPROBE_SCORE_MAX / 4;
        }
        AVPROBE_SCORE_MAX
    }

    #[must_use]
    pub fn header(&self) -> &ApeHeader {
        &self.header
    }

    #[must_use]
    pub fn frames(&self) -> &[ApeFrame] {
        &self.frames
    }

    #[must_use]
    pub fn current_frame(&self) -> usize {
        self.currentframe
    }

    /// Offset of the trailing APE tag (0 = none).
    #[must_use]
    pub fn apetag_start(&self) -> i64 {
        self.apetag_start
    }

    /// Text fields of the trailing APE tag (upstream `AVFormatContext`
    /// metadata; this crate has no format-level metadata dictionary).
    #[must_use]
    pub fn tags(&self) -> &[(String, String)] {
        &self.tags
    }

    /// Raw stored filename bytes of every binary field parsed from the
    /// trailing APE tag (the lossless complement of the lossy UTF-8 strings
    /// in `AVStream::metadata`).
    #[must_use]
    pub fn tag_filenames(&self) -> &[ApeBinaryTagFilename] {
        &self.tag_filenames
    }

    fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.frames.clear();
        self.tags.clear();
        self.tag_filenames.clear();
        self.apetag_start = 0;
        self.currentframe = 0;
        self.started = false;
        self.data_offset = 0;

        let mut r = ByteReader::new(io);

        // Skip any leading junk such as id3v2 tags (the generic layer has
        // already repositioned the stream by the time read_header runs).
        let junklength = r.tell() as u32;
        let mut h = ApeHeader {
            junklength,
            ..ApeHeader::default()
        };

        if r.rl32() != u32::from_le_bytes(*b"MAC ") {
            return Err(AVERROR_INVALIDDATA);
        }
        h.fileversion = r.rl16() as i16;
        if !(APE_MIN_VERSION..=APE_MAX_VERSION).contains(&h.fileversion) {
            return Err(AVERROR_PATCHWELCOME);
        }

        if h.fileversion >= 3980 {
            h.padding1 = r.rl16() as i16;
            h.descriptorlength = r.rl32();
            h.headerlength = r.rl32();
            h.seektablelength = r.rl32();
            h.wavheaderlength = r.rl32();
            h.audiodatalength = r.rl32();
            h.audiodatalength_high = r.rl32();
            h.wavtaillength = r.rl32();
            r.read(&mut h.md5);

            // Unknown trailing bytes of the descriptor (future compatibility).
            if h.descriptorlength > 52 {
                r.skip(h.descriptorlength - 52);
            }

            h.compressiontype = r.rl16();
            h.formatflags = r.rl16();
            h.blocksperframe = r.rl32();
            h.finalframeblocks = r.rl32();
            h.totalframes = r.rl32();
            h.bps = r.rl16();
            h.channels = r.rl16();
            h.samplerate = r.rl32();
        } else {
            h.descriptorlength = 0;
            h.headerlength = 32;

            h.compressiontype = r.rl16();
            h.formatflags = r.rl16();
            h.channels = r.rl16();
            h.samplerate = r.rl32();
            h.wavheaderlength = r.rl32();
            h.wavtaillength = r.rl32();
            h.totalframes = r.rl32();
            h.finalframeblocks = r.rl32();

            if h.formatflags & MAC_FORMAT_FLAG_HAS_PEAK_LEVEL != 0 {
                r.skip(4); // peak level
                h.headerlength += 4;
            }
            if h.formatflags & MAC_FORMAT_FLAG_HAS_SEEK_ELEMENTS != 0 {
                h.seektablelength = r.rl32();
                h.headerlength += 4;
                h.seektablelength = h.seektablelength.wrapping_mul(4);
            } else {
                h.seektablelength = h.totalframes.wrapping_mul(4);
            }

            h.bps = if h.formatflags & MAC_FORMAT_FLAG_8_BIT != 0 {
                8
            } else if h.formatflags & MAC_FORMAT_FLAG_24_BIT != 0 {
                24
            } else {
                16
            };

            h.blocksperframe = if h.fileversion >= 3950 {
                73_728 * 4
            } else if h.fileversion >= 3900
                || (h.fileversion >= 3800 && h.compressiontype >= 4000)
            {
                73_728
            } else {
                9_216
            };

            // Skip any stored wav header.
            if h.formatflags & MAC_FORMAT_FLAG_CREATE_WAV_HEADER == 0 {
                r.skip(h.wavheaderlength);
            }
        }

        if h.totalframes == 0 || r.eof() {
            return Err(-22); // AVERROR(EINVAL): no frames in the file
        }
        if h.totalframes > u32::MAX / APE_FRAME_C_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if h.seektablelength / 4 < h.totalframes {
            return Err(AVERROR_INVALIDDATA);
        }

        let tf = h.totalframes as usize;
        let mut frames: Vec<ApeFrame> = Vec::new();
        frames.try_reserve_exact(tf).map_err(|_| -12i32)?; // AVERROR(ENOMEM)

        h.firstframe = h
            .junklength
            .wrapping_add(h.descriptorlength)
            .wrapping_add(h.headerlength)
            .wrapping_add(h.seektablelength)
            .wrapping_add(h.wavheaderlength);
        if h.fileversion < 3810 {
            h.firstframe = h.firstframe.wrapping_add(h.totalframes);
        }
        h.totalsamples = h.finalframeblocks;
        if h.totalframes > 1 {
            h.totalsamples = h
                .totalsamples
                .wrapping_add(h.blocksperframe.wrapping_mul(h.totalframes - 1));
        }

        frames.push(ApeFrame {
            pos: i64::from(h.firstframe),
            nblocks: h.blocksperframe as i32,
            skip: 0,
            size: 0,
            pts: 0,
        });
        let _ = r.rl32(); // seektable[0]
        for i in 1..tf {
            let seektable_entry = r.rl32();
            // C computes `seektable_entry + junklength` in uint32_t
            // (wrapping) before assigning to int64_t.
            let pos = i64::from(seektable_entry.wrapping_add(h.junklength));
            frames.push(ApeFrame {
                pos,
                nblocks: h.blocksperframe as i32,
                skip: ((pos - frames[0].pos) & 3) as i32,
                size: 0,
                pts: 0,
            });
            frames[i - 1].size = pos - frames[i - 1].pos;
            if r.eof() {
                return Err(AVERROR_INVALIDDATA); // seektable truncated
            }
        }
        r.skip(h.seektablelength / 4 - h.totalframes);

        let last = tf - 1;
        frames[last].nblocks = h.finalframeblocks as i32;
        // Final packet size from the total file size when available.
        let file_size = r.size();
        let mut final_size: i64 = 0;
        if file_size > 0 {
            final_size = file_size - frames[last].pos - i64::from(h.wavtaillength);
            final_size -= final_size & 3;
        }
        if file_size <= 0 || final_size <= 0 {
            final_size = i64::from(h.finalframeblocks) * 8;
        }
        frames[last].size = final_size;

        for frame in &mut frames {
            if frame.skip != 0 {
                frame.pos -= i64::from(frame.skip);
                frame.size += i64::from(frame.skip);
            }
            if frame.size > i64::from(i32::MAX) - 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            frame.size = (frame.size + 3) & !3;
        }

        if h.fileversion < 3810 {
            for i in 0..tf {
                let bits = r.r8();
                if i != 0 && bits != 0 {
                    frames[i - 1].size += 4;
                }
                frames[i].skip <<= 3;
                frames[i].skip += i32::from(bits);
                if r.eof() {
                    return Err(AVERROR_INVALIDDATA); // bittable truncated
                }
            }
        }

        // Build the stream.
        let total_blocks: i64 = if h.totalframes == 0 {
            0
        } else {
            i64::from(h.totalframes - 1) * i64::from(h.blocksperframe)
                + i64::from(h.finalframeblocks)
        };
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_APE;
            st.codecpar.codec_tag = mktag(b'A', b'P', b'E', b' ') as u32;
            st.codecpar.ch_layout.nb_channels = i32::from(h.channels);
            st.codecpar.sample_rate = h.samplerate as i32;
            st.codecpar.bits_per_coded_sample = i32::from(h.bps);
            st.nb_frames = i64::from(h.totalframes);
            st.start_time = 0;
            st.duration = total_blocks;
            // avformat_new_stream() gives every input stream the MPEG-like
            // default time base, then ape_read_header() calls
            // avpriv_set_pts_info(st, 64, 1, samplerate). The second call is
            // ignored for an invalid time base (sample rate 0), leaving the
            // default - exactly like upstream ("Ignoring attempt to set
            // invalid timebase 1/0 for st:0").
            avpriv_set_pts_info(st, 33, 1, 90000);
            avpriv_set_pts_info(st, 64, 1, h.samplerate);
            let mut extradata = Vec::with_capacity(APE_EXTRADATA_SIZE);
            extradata.extend_from_slice(&h.fileversion.to_le_bytes());
            extradata.extend_from_slice(&h.compressiontype.to_le_bytes());
            extradata.extend_from_slice(&h.formatflags.to_le_bytes());
            st.codecpar.extradata = extradata;
        }
        let stream_time_base = ctx.streams.first().map_or(AV_TIME_BASE_Q, |st| st.time_base);

        let mut pts = 0i64;
        for frame in &mut frames {
            frame.pts = pts;
            pts += i64::from(h.blocksperframe);
        }

        ctx.format_name = "ape".to_string();
        ctx.format_long_name = "Monkey's Audio".to_string();
        ctx.start_time = 0;
        // update_stream_timings(): duration only when it is positive, else
        // AV_NOPTS_VALUE stays.
        let duration = av_rescale_q(total_blocks, stream_time_base, AV_TIME_BASE_Q);
        ctx.duration = if duration > 0 {
            duration
        } else {
            AV_NOPTS_VALUE
        };

        // Trailing APE tag (metadata and tag-payload streams; the final
        // packet size already included the tag bytes, exactly like upstream,
        // because it is computed from the file size before this).
        //
        // ape.c: `if (pb->seekable & AVIO_SEEKABLE_NORMAL) { ff_ape_parse_tag(s);
        // avio_seek(pb, 0, SEEK_SET); }`. On a non-seekable stream the tag
        // parse would have to read (and discard) everything up to the footer
        // just to seek back, so it is skipped entirely; the caller-provided
        // flag stands in for the AVIOContext field this port's AvioRead does
        // not have.
        if self.seekable {
            let (tag_start, filenames) = ape_parse_tag_with_filenames(ctx, r.io());
            self.apetag_start = tag_start;
            self.tag_filenames = filenames;
            self.tags = ape_tag_fields(ctx.metadata.as_ref());
            let _ = r.seek(0, 0); // upstream ignores the result too
        }

        // avformat_open_input records s->data_offset = avio_tell(pb) after
        // read_header: 0 for a seekable file (the trailing-tag branch above
        // rewinds), otherwise wherever the header parse stopped.
        self.data_offset = r.tell();
        self.header = h;
        self.frames = frames;
        self.started = true;
        Ok(())
    }

    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        if self.currentframe >= self.frames.len() {
            return Err(AVERROR_EOF);
        }
        let cur = self.currentframe;
        let frame = self.frames[cur];
        io.avio_seek(frame.pos, 0)?;

        // Blocks in this frame: the last one carries the final frame blocks.
        let nblocks = if cur == self.frames.len() - 1 {
            self.header.finalframeblocks as i32
        } else {
            self.header.blocksperframe as i32
        };

        if frame.size <= 0 || frame.size > i64::from(i32::MAX) - APE_PKT_HEADER_SIZE as i64 {
            self.currentframe += 1;
            return Err(AVERROR_INVALIDDATA);
        }
        let size = frame.size as usize;
        let mut data = Vec::new();
        data.try_reserve_exact(size + APE_PKT_HEADER_SIZE)
            .map_err(|_| -12i32)?; // AVERROR(ENOMEM)
        data.resize(size + APE_PKT_HEADER_SIZE, 0);
        data[0..4].copy_from_slice(&nblocks.to_le_bytes());
        data[4..8].copy_from_slice(&frame.skip.to_le_bytes());

        let mut total = 0usize;
        let mut error = 0i32;
        while total < size {
            match io.avio_read(&mut data[APE_PKT_HEADER_SIZE + total..]) {
                Ok(0) => break,
                Ok(n) => total += n,
                Err(e) => {
                    error = e;
                    break;
                }
            }
        }
        if total == 0 {
            // avio_read() reports the error only when nothing was consumed,
            // and returns AVERROR_EOF at EOF (aviobuf.c).
            if error != 0 {
                return Err(error);
            }
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
        }

        let mut pkt = AVPacket::new(&data[..total + APE_PKT_HEADER_SIZE]);
        pkt.pts = frame.pts;
        // compute_pkt_fields: presentation is not delayed for APE, dts = pts.
        pkt.dts = frame.pts;
        pkt.stream_index = 0;
        pkt.duration = i64::from(nblocks);
        // compute_pkt_fields: ff_is_intra_only(AV_CODEC_ID_APE) sets KEY.
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        self.currentframe += 1;
        Ok(pkt)
    }

    fn read_seek_impl(&mut self, io: &mut dyn AvioRead, ts: i64, flags: i32) -> Result<(), i32> {
        // ape_read_seek: av_index_search_timestamp(st, timestamp, flags).
        // AVSEEK_FLAG_BACKWARD selects the last entry with pts <= ts, without
        // it the first entry with pts >= ts; AVSEEK_FLAG_BYTE/ANY/FRAME do not
        // affect the search (the index holds timestamp keyframes only).
        let index = index_search_timestamp(&self.frames, ts, flags & AVSEEK_FLAG_BACKWARD != 0);
        if index < 0 {
            return Err(-1);
        }
        io.avio_seek(self.frames[index as usize].pos, 0)?;
        self.currentframe = index as usize;
        Ok(())
    }

    /// `ape_read_seek()` with the full `AVSEEK_FLAG_*` set. The
    /// [`InputFormat`] trait only forwards `by_bytes`, so this entry point
    /// exists to honour `AVSEEK_FLAG_BACKWARD` (upstream passes `flags`
    /// straight to `av_index_search_timestamp`). The single APE stream is
    /// implied, so no `stream_index` is needed.
    pub fn read_seek_flags(
        &mut self,
        io: &mut dyn AvioRead,
        ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        self.read_seek_impl(io, ts, flags)
    }
}

/// Port of `ff_index_search_timestamp` for a keyframe-only index.
fn index_search_timestamp(entries: &[ApeFrame], wanted_timestamp: i64, backward: bool) -> i32 {
    let nb_entries = entries.len() as i32;
    let mut a: i32 = -1;
    let mut b: i32 = nb_entries;

    // Optimize appending index entries at the end.
    if b > 0 && entries[(b - 1) as usize].pts < wanted_timestamp {
        a = b - 1;
    }
    while b - a > 1 {
        let m = (a + b) >> 1;
        let timestamp = entries[m as usize].pts;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let m = if backward { a } else { b };
    // Every APE index entry is AVINDEX_KEYFRAME, so the upstream
    // non-keyframe scan is a no-op.
    if m == nb_entries { -1 } else { m }
}

impl InputFormat for ApeDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ape"
    }

    fn long_name(&self) -> &'static str {
        "Monkey's Audio"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.read_header_impl(ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        self.read_packet_impl(ctx, io)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // The trait folds the seek flags into `by_bytes`; AVSEEK_FLAG_BYTE
        // does not change ape_read_seek's timestamp index search.
        self.read_seek_impl(io, ts, if by_bytes { AVSEEK_FLAG_BYTE } else { 0 })
    }
}
