//! FLAC demuxer — container side of `libavformat/flacdec.c`:
//! `fLaC` marker + metadata blocks (STREAMINFO → extradata), audio
//! frames as packets. Frame boundaries are found by walking the frame
//! bits exactly as the decoder consumes them (header, subframe
//! warmup/coefficients, Rice residuals, CRC-16 footer) without
//! materializing samples; this mirrors upstream's
//! `ff_flac_parse_file`-style sync search closely enough that packet
//! sizes/pts match `ffprobe -show_packets` on conforming files.
//!
//! The metadata loop is the literal `flac_read_header` switch: STREAMINFO
//! (extradata, time base, duration), CUESHEET → chapters, PICTURE →
//! attached-pic streams, SEEKTABLE → keyframe index entries (with
//! `AVFMT_FLAG_FAST_SEEK`), VORBIS_COMMENT → `AVFormatContext.metadata`
//! (tags, `CHAPTERxxx` chapters, base64 cover art,
//! `WAVEFORMATEXTENSIBLE_CHANNEL_MASK`); see [`crate::metadata`]. The
//! seekable index is exposed through [`FlacDemuxer::seek_points`] and
//! [`InputFormat::read_seek`] because the local `AVStream` has no
//! `index_entries` field.
//!
//! # Adaptations
//!
//! * The local `AVStream` has no `index_entries`, so the SEEKTABLE index
//!   lives on [`FlacDemuxer`] and is exposed through [`FlacDemuxer::seek_points`].
//!   Picture payloads go to `AVStream.attached_pic` like upstream, and are
//!   mirrored into `codecpar.extradata` for compatibility (see
//!   [`crate::picture`]). `avformat_queue_attached_pictures()` runs above the
//!   demuxer; the core port is `rustmpeg_format_core::seek`. Raw audio packets
//!   are walked by the demuxer itself instead of
//!   `ff_raw_read_partial_packet` + the FLAC parser, so packet pts/duration
//!   come from the frame walker. `flac_read_timestamp` (used by the generic
//!   binary-search seek) drives the FLAC parser of [`crate::flac_parser`]
//!   over `raw_packet_size` reads of the IO exactly like upstream.
//! * ReplayGain is exposed as [`FlacDemuxer::replaygain`] instead of
//!   `AV_PKT_DATA_REPLAYGAIN` coded side data.
//! * `AVFormatContext.event_flags` (`AVFMT_EVENT_FLAG_METADATA_UPDATED`) is
//!   not modelled.
//! * Leading ID3v2 tags are handled like `FF_INFMT_FLAG_ID3V2_AUTO`
//!   (`avformat_open_input` runs `ff_id3v2_read_dict()` before
//!   `flac_read_header`): the prefix is parsed by [`crate::id3v2`] into
//!   `AVFormatContext.id3v2_meta` (text frames, TXXX, COMM/USLT, date
//!   merge, metadata conversions) and the extra meta (`APIC`/`CHAP`/`GEOB`/
//!   `PRIV`) is collected. After `read_header` the `avformat_open_input()`
//!   merge rule runs (the ID3v2 tags are used only when the FLAC produced no
//!   metadata itself), followed by `ff_id3v2_parse_apic()`,
//!   `ff_id3v2_parse_chapters()` and `ff_id3v2_parse_priv()`. A caller may
//!   also pre-fill `AVFormatContext.id3v2_meta`; the parsed tags are merged
//!   into it (`AV_DICT_DONT_OVERWRITE`). The ID3v2 prefix bytes stay in the
//!   demuxer buffer so packet positions remain absolute file positions.
//! * A file without the `fLaC` marker sets the `sr_table` time base of
//!   `flac_read_header` and is then handled by peeking its first frame
//!   header (upstream leaves codecpar to the FLAC parser).
//! * [`FlacDemuxer::probe_bytes`] is the literal 9.1 `flac_probe()` /
//!   `raw_flac_probe()`.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, avcodec_parameters_to_context, AVCodecContext,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, PARSER_FLAG_USE_CODEC_TS,
};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{flags, InputFormat, AVFormatContext};
use rustmpeg_format_core::format::{
    ff_id3v2_match, ff_id3v2_tag_len, AVPROBE_SCORE_EXTENSION, AVPROBE_SCORE_MAX,
    ID3V2_DEFAULT_MAGIC, ID3V2_HEADER_SIZE,
};
use rustmpeg_format_core::replaygain::{ff_replaygain_export, AVReplayGain};
use rustmpeg_format_core::seek::{
    avformat_seek_file, ff_index_search_timestamp, AVIndexEntry, SeekContext, SeekStream,
    AV_INDEX_ENTRY_SIZE,
};
use rustmpeg_util::{
    pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, AV_NOPTS_VALUE,
};

/// `RAW_PACKET_SIZE` (rawdec.c): default of the `raw_packet_size` option used
/// by `ff_raw_read_partial_packet()` (called by `flac_read_timestamp`).
pub const RAW_PACKET_SIZE: i32 = 1024;

/// `AVERROR(EAGAIN)`.
const AVERROR_EAGAIN: i32 = rustmpeg_codec_core::traits::AVERROR_EAGAIN;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

use crate::metadata::{
    apply_channel_mask, parse_block_header, parse_cuesheet, parse_seektable, parse_vorbis_comment,
    ChapterIdState, FLAC_METADATA_TYPE_CUESHEET, FLAC_METADATA_TYPE_PICTURE,
    FLAC_METADATA_TYPE_SEEKTABLE, FLAC_METADATA_TYPE_STREAMINFO, FLAC_METADATA_TYPE_VORBIS_COMMENT,
};
use crate::picture::{parse_picture_with_options, PictureParseOptions};

#[derive(Debug, Clone, Default)]
pub struct FlacStreamInfo {
    pub sample_rate: i32,
    pub channels: i32,
    pub bps: i32,
    pub total_samples: i64,
}

/// Parse the 34-byte STREAMINFO body (same bit layout as the decoder's
/// `ff_flac_parse_streaminfo` core: 20b sr, 3b ch-1, 4b bps-1, 36b total).
pub fn parse_streaminfo_body(d: &[u8]) -> Option<FlacStreamInfo> {
    if d.len() < 34 {
        return None;
    }
    let v = |o: usize| d[o] as u32;
    Some(FlacStreamInfo {
        sample_rate: ((v(10) << 12) | (v(11) << 4) | (v(12) >> 4)) as i32,
        channels: (((v(12) >> 1) & 0x7) + 1) as i32,
        bps: ((((v(12) & 0x1) << 4) | (v(13) >> 4)) + 1) as i32,
        total_samples: (((v(13) & 0x0F) as i64) << 32)
            | ((v(14) as i64) << 24)
            | ((v(15) as i64) << 16)
            | ((v(16) as i64) << 8)
            | v(17) as i64,
    })
}

/// Byte at `i`, or 0: `AVProbeData` guarantees `AVPROBE_PADDING_SIZE` zero
/// bytes after `buf_size`, which an exact Rust slice models with this read.
fn probe_byte(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

/// `raw_flac_probe()`: validate the fixed frame-header fields in bytes 2-3.
fn raw_flac_probe(buf: &[u8]) -> i32 {
    if probe_byte(buf, 2) & 0xF0 == 0 {
        return 0; // blocksize code invalid
    }
    if probe_byte(buf, 2) & 0x0F == 0x0F {
        return 0; // sample rate code invalid
    }
    // channel mode invalid; C: FLAC_MAX_CHANNELS + FLAC_CHMODE_MID_SIDE << 4
    // (shift binds looser than +, so (8 + 3) << 4 = 0xB0: ch_assign >= 11).
    if u32::from(probe_byte(buf, 3) & 0xF0) >= (8 + 3) << 4 {
        return 0;
    }
    if probe_byte(buf, 3) & 0x06 == 0x06 {
        return 0; // bits per sample code invalid
    }
    if probe_byte(buf, 3) & 0x01 == 0x01 {
        return 0; // reserved bit set
    }
    AVPROBE_SCORE_EXTENSION / 4 + 1
}

/// `flac_probe()`: raw frame sync first, then `fLaC` + STREAMINFO checks.
#[must_use]
pub fn flac_probe(buf: &[u8]) -> i32 {
    if (u16::from(probe_byte(buf, 0)) << 8 | u16::from(probe_byte(buf, 1))) & 0xFFFE == 0xFFF8 {
        return raw_flac_probe(buf);
    }
    // file header + metadata header + checked bytes of streaminfo
    if buf.len() >= 4 + 4 + 13 {
        let typ = probe_byte(buf, 4) & 0x7F;
        let size = i32::from(probe_byte(buf, 5)) << 16
            | i32::from(probe_byte(buf, 6)) << 8
            | i32::from(probe_byte(buf, 7));
        let min_block_size = u16::from_be_bytes([probe_byte(buf, 8), probe_byte(buf, 9)]);
        let max_block_size = u16::from_be_bytes([probe_byte(buf, 10), probe_byte(buf, 11)]);
        let sample_rate = (i32::from(probe_byte(buf, 18)) << 16
            | i32::from(probe_byte(buf, 19)) << 8
            | i32::from(probe_byte(buf, 20)))
            >> 4;
        if &buf[0..4] != b"fLaC" {
            return 0;
        }
        if typ == FLAC_METADATA_TYPE_STREAMINFO
            && size == 34 // FLAC_STREAMINFO_SIZE
            && min_block_size >= 16
            && max_block_size >= min_block_size
            && sample_rate != 0
            && sample_rate <= 655_350
        {
            return AVPROBE_SCORE_MAX;
        }
        return AVPROBE_SCORE_EXTENSION;
    }
    0
}

/// Leading ID3v2 tags that `ff_id3v2_read_dict()` consumes before
/// `flac_read_header` (`FF_INFMT_FLAG_ID3V2_AUTO`): consecutive tags, each
/// `ff_id3v2_tag_len` bytes (10-byte header + syncsafe size + optional
/// 10-byte footer). The C loop reads a 10-byte header, so fewer than
/// `ID3v2_HEADER_SIZE` remaining bytes stop it.
fn id3v2_strip_len(data: &[u8]) -> usize {
    let mut off = 0usize;
    while data.len().saturating_sub(off) >= ID3V2_HEADER_SIZE as usize
        && ff_id3v2_match(&data[off..], ID3V2_DEFAULT_MAGIC)
    {
        let len = ff_id3v2_tag_len(&data[off..]);
        if len <= 0 {
            break;
        }
        off += len as usize;
    }
    off
}

/// `sr_table` (flacdec.c): sample rate code -> rate/50.
const SR_TABLE: [u16; 16] = [
    0, 1764, 3528, 3840, 160, 320, 441, 480, 640, 882, 960, 1920, 0, 0, 0, 0,
];

/// `const int sample_rate = 50 * sr_table[(marker >> 16) & 0xF]` of
/// `flac_read_header`'s "no fLaC marker" branch, where `marker` is the
/// little-endian first 32 bits of the stream (`avio_rl32`): byte 2's low
/// nibble is the frame-header sample rate code.
fn raw_frame_sample_rate(marker: u32) -> i32 {
    50 * i32::from(SR_TABLE[((marker >> 16) & 0xF) as usize])
}

#[derive(Debug)]
pub struct FlacDemuxer {
    data: Vec<u8>,
    pos: usize,
    info: Option<FlacStreamInfo>,
    /// STREAMINFO 34-byte body, copied verbatim to `codecpar.extradata`
    /// exactly like `flac_read_header` (upstream stores the bare metadata
    /// block body, not the "fLaC"+header form the encoder produces).
    streaminfo_body: Vec<u8>,
    next_pts: i64,
    started: bool,
    /// `AVFormatContext.error_recognition` (picture block error handling).
    pub error_recognition: i32,
    /// `AVFormatContext.strict_std_compliance` (picture truncation workaround).
    pub strict_std_compliance: i32,
    /// `FLACDecContext.found_seektable` (read_seek requires it).
    pub found_seektable: bool,
    /// ReplayGain exported from the VorbisComment tags
    /// (`ff_replaygain_export`). Upstream attaches the payload as
    /// `AV_PKT_DATA_REPLAYGAIN` coded side data on the stream; the local
    /// `AVCodecParameters` has no coded side data, so the value is exposed
    /// here instead.
    pub replaygain: Option<AVReplayGain>,
    /// `AVStream.index_entries` built from the SEEKTABLE (the local
    /// `AVStream` has no index field; see [`FlacDemuxer::seek_points`]).
    seek_entries: Vec<AVIndexEntry>,
    seek_nb: i32,
    seek_allocated: u32,
    /// `FormatContextInternal.chapter_ids_monotonic` for `avpriv_new_chapter`.
    chapter_state: ChapterIdState,
    /// `FFRawDemuxerContext.raw_packet_size` (rawdec.c, default 1024): read
    /// size of `ff_raw_read_partial_packet` used by `flac_read_timestamp`.
    pub raw_packet_size: i32,
    /// `FLACDecContext.parser_dec`: allocated on the first
    /// `flac_read_timestamp` call with `avcodec_alloc_context3(NULL)` +
    /// `avcodec_parameters_to_context(st->codecpar)` and kept until
    /// `flac_close`.
    parser_dec: Option<AVCodecContext>,
    /// `AVFormatContext.data_offset` recorded by `avformat_open_input` after
    /// `read_header`: the byte position of the first audio frame (or of the
    /// first raw frame when there is no `fLaC` marker).
    pub data_offset: i64,
}

impl Default for FlacDemuxer {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
            info: None,
            streaminfo_body: Vec::new(),
            next_pts: 0,
            started: false,
            error_recognition: crate::picture::AV_EF_CRCCHECK,
            strict_std_compliance: crate::picture::FF_COMPLIANCE_NORMAL,
            found_seektable: false,
            replaygain: None,
            seek_entries: Vec::new(),
            seek_nb: 0,
            seek_allocated: 0,
            chapter_state: ChapterIdState::default(),
            raw_packet_size: RAW_PACKET_SIZE,
            parser_dec: None,
            data_offset: 0,
        }
    }
}

impl FlacDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Probe score: the literal 9.1 `flac_probe()` (see [`flac_probe`]).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        flac_probe(data)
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

    /// The SEEKTABLE-derived index entries (`AVStream.index_entries`
    /// upstream), with absolute byte positions after `reset_index_position`.
    #[must_use]
    pub fn seek_points(&self) -> &[AVIndexEntry] {
        &self.seek_entries[..self.seek_nb.max(0) as usize]
    }

    /// `flac_read_header`'s metadata loop after any ID3v2 prefix: `start` is
    /// the offset of the `fLaC` marker. The audio stream already exists
    /// (upstream creates it first), so blocks are processed in file order
    /// exactly like the C switch. Returns the offset of the first audio
    /// frame (= `avio_tell(s->pb)` at the end).
    fn read_metadata(&mut self, ctx: &mut AVFormatContext, start: usize) -> Result<usize, i32> {
        // Borrow the file bytes independently of `&mut self` while the
        // block handlers mutate the demuxer state.
        let d = std::mem::take(&mut self.data);
        let r = self.read_metadata_inner(ctx, &d, start);
        self.data = d;
        r
    }

    fn read_metadata_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        d: &[u8],
        start: usize,
    ) -> Result<usize, i32> {
        let mut pos = start + 4; // after the fLaC marker
        let mut found_streaminfo = false;
        loop {
            if pos + 4 > d.len() {
                // avio_read() of the 4-byte header returned short -> EOF.
                return Err(AVERROR_EOF);
            }
            let (last, typ, size) =
                parse_block_header(&[d[pos], d[pos + 1], d[pos + 2], d[pos + 3]]);
            let body = pos + 4;
            let buffered = matches!(
                typ,
                FLAC_METADATA_TYPE_STREAMINFO
                    | FLAC_METADATA_TYPE_SEEKTABLE
                    | FLAC_METADATA_TYPE_VORBIS_COMMENT
                    | FLAC_METADATA_TYPE_CUESHEET
                    | FLAC_METADATA_TYPE_PICTURE
            );
            if body + size > d.len() {
                // Buffered types fail ffio_read_size with INVALIDDATA. The
                // others go through avio_skip() = avio_seek(SEEK_CUR), which
                // on a seekable input happily moves past EOF: if the block is
                // the last one the loop ends and read_header succeeds, else
                // the next 4-byte header read returns AVERROR_EOF (verified:
                // ffprobe 9.1 prints "End of file" for a FLAC whose
                // APPLICATION block is cut short).
                if buffered || !found_streaminfo {
                    return Err(AVERROR_INVALIDDATA);
                }
                if last {
                    return Ok(body + size);
                }
                return Err(AVERROR_EOF);
            }
            let block = &d[body..body + size];

            match typ {
                FLAC_METADATA_TYPE_STREAMINFO => {
                    // STREAMINFO can only occur once, and must be 34 bytes.
                    if found_streaminfo || size != 34 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    found_streaminfo = true;
                    self.info = parse_streaminfo_body(block);
                    self.streaminfo_body = block.to_vec();
                    let st = &mut ctx.streams[0];
                    st.codecpar.extradata = block.to_vec();
                    // sample rate and sample count from the STREAMINFO header
                    if let Some(i) = &self.info {
                        if i.sample_rate > 0 {
                            // avpriv_set_pts_info(st, 64, 1, samplerate)
                            avpriv_set_pts_info(st, 64, 1, i.sample_rate as u32);
                            if i.total_samples > 0 {
                                st.duration = i.total_samples;
                            }
                        }
                    }
                }
                FLAC_METADATA_TYPE_CUESHEET => {
                    let tb = ctx
                        .streams
                        .first()
                        .map_or(AVRational::new(0, 1), |st| st.time_base);
                    parse_cuesheet(ctx, &mut self.chapter_state, block, tb)?;
                }
                FLAC_METADATA_TYPE_PICTURE => {
                    let opts = PictureParseOptions {
                        error_recognition: self.error_recognition,
                        truncate_workaround: true,
                        strict_std_compliance: self.strict_std_compliance,
                    };
                    parse_picture_with_options(ctx, block, size, opts)?;
                }
                FLAC_METADATA_TYPE_SEEKTABLE => {
                    self.found_seektable = true;
                    if ctx.flags & flags::FAST_SEEK != 0 {
                        parse_seektable(
                            &mut self.seek_entries,
                            &mut self.seek_nb,
                            &mut self.seek_allocated,
                            block,
                        );
                    }
                }
                FLAC_METADATA_TYPE_VORBIS_COMMENT => {
                    // STREAMINFO must be the first block for this branch.
                    if !found_streaminfo {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let opts = PictureParseOptions {
                        error_recognition: self.error_recognition,
                        truncate_workaround: false,
                        strict_std_compliance: self.strict_std_compliance,
                    };
                    // ff_vorbis_comment() mutates s->metadata while creating
                    // picture streams; split the borrow like the C pointer.
                    let mut meta = ctx.metadata.take();
                    let ret = parse_vorbis_comment(
                        ctx,
                        &mut meta,
                        block,
                        true,
                        opts,
                        &mut self.chapter_state,
                    );
                    ctx.metadata = meta;
                    // A parse error only logs a warning; a positive return
                    // sets AVFMT_EVENT_FLAG_METADATA_UPDATED (no local field).
                    let _ = ret;
                    apply_channel_mask(ctx);
                }
                _ => {
                    // STREAMINFO must be the first block.
                    if !found_streaminfo {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            pos = body + size;
            if last {
                break;
            }
        }
        Ok(pos)
    }

    /// `FLACDecContext.parser_dec` after the first
    /// [`Self::read_timestamp`] call (upstream `flac_close` frees it; Rust
    /// drops it with the demuxer).
    #[must_use]
    pub fn parser_dec(&self) -> Option<&AVCodecContext> {
        self.parser_dec.as_ref()
    }

    /// `ff_raw_read_partial_packet()` read half (rawdec.c): read up to
    /// `raw_packet_size` bytes. `avio_read_partial()` reports `AVERROR_EOF`
    /// at end of file, while the local `AvioRead::avio_read` returns 0.
    /// Returns `(ret, payload)`.
    fn read_partial_packet(&mut self, io: &mut dyn AvioRead) -> (i32, Vec<u8>) {
        if self.raw_packet_size <= 0 {
            // AVOption range is 1..INT_MAX.
            return (AVERROR_EINVAL, Vec::new());
        }
        let mut buf = vec![0u8; self.raw_packet_size as usize];
        match io.avio_read(&mut buf) {
            Ok(0) => (AVERROR_EOF, Vec::new()),
            Ok(n) => {
                buf.truncate(n);
                (n as i32, buf)
            }
            Err(e) => (e, Vec::new()),
        }
    }

    /// `flac_read_timestamp()` (`libavformat/flacdec.c`, release/9.1).
    ///
    /// Seeks to `*ppos`, feeds `ff_raw_read_partial_packet` chunks through the
    /// FLAC parser (`av_parser_init(st->codecpar->codec_id)` with
    /// `PARSER_FLAG_USE_CODEC_TS` and a persistent `parser_dec` context) until
    /// a parsed frame has a timestamp, then updates `*ppos` to that frame's
    /// start (`parser->next_frame_offset - size`) and returns the timestamp.
    /// `AV_NOPTS_VALUE` when no timestamp is found.
    ///
    /// `pos_limit` is unused, exactly like the C function.
    pub fn read_timestamp(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        ppos: &mut i64,
        _pos_limit: i64,
    ) -> i64 {
        let mut pts = AV_NOPTS_VALUE;

        if !matches!(io.avio_seek(*ppos, 0), Ok(p) if p >= 0) {
            return AV_NOPTS_VALUE;
        }

        // C: AVStream *st = s->streams[stream_index];
        if stream_index < 0 || stream_index as usize >= ctx.streams.len() {
            return AV_NOPTS_VALUE;
        }

        if self.parser_dec.is_none() {
            let mut dec = avcodec_alloc_context3(None);
            if let Err(ret) = avcodec_parameters_to_context(
                &mut dec,
                &ctx.streams[stream_index as usize].codecpar,
            ) {
                return i64::from(ret);
            }
            self.parser_dec = Some(dec);
        }

        // av_parser_init(st->codecpar->codec_id) over parser_list[]; the
        // local parser list is explicit and holds ff_flac_parser.
        let registry = crate::flac_parser::flac_parser_registry();
        let codec_id = ctx.streams[stream_index as usize].codecpar.codec_id;
        let Some(mut parser) = av_parser_init(&registry, codec_id) else {
            return AV_NOPTS_VALUE;
        };
        parser.flags |= PARSER_FLAG_USE_CODEC_TS;

        let mut ret: i32 = 0;
        loop {
            let mut data: Vec<u8> = Vec::new();

            if ret >= 0 || ret == AVERROR_EAGAIN {
                // ret = ff_raw_read_partial_packet(s, pkt);
                let (r, d) = self.read_partial_packet(io);
                ret = r;
                data = d;
            }
            if ret == 0 {
                // av_packet_unref(pkt); continue;
                continue;
            }
            if ret < 0 {
                if ret == AVERROR_EAGAIN {
                    continue;
                }
                // av_packet_unref(pkt): pkt->size = 0 and pkt->pts/dts =
                // AV_NOPTS_VALUE; the parser still gets the empty flush call.
                data = Vec::new();
            }

            let avctx = self
                .parser_dec
                .as_mut()
                .expect("parser_dec was just allocated");
            let pkt = match av_parser_parse2(
                &mut parser,
                avctx,
                &data,
                AV_NOPTS_VALUE,
                AV_NOPTS_VALUE,
                *ppos,
            ) {
                Ok((_, pkt)) => pkt,
                // av_parser_parse2 only returns an error for the C assert1
                // conditions (no parser / mismatched codec id).
                Err(_) => return AV_NOPTS_VALUE,
            };
            let size = pkt.map_or(0, |p| p.size());
            if size != 0 {
                if parser.pts != AV_NOPTS_VALUE {
                    // seeking may not have started from beginning of a frame
                    // calculate frame start position from next frame backwards
                    *ppos = parser.next_frame_offset - size as i64;
                    pts = parser.pts;
                    break;
                }
            } else if ret < 0 {
                break;
            }
        }
        pts
    }

    /// `flac_seek()` (`libavformat/flacdec.c`) with the full C `flags`
    /// (`AVSEEK_FLAG_BACKWARD` included). The SEEKTABLE index lives on the
    /// demuxer because the local `AVStream` has no `index_entries`.
    pub fn read_seek_flags(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        timestamp: i64,
        seek_flags: i32,
    ) -> Result<(), i32> {
        if !self.found_seektable || ctx.flags & flags::FAST_SEEK == 0 {
            return Err(-1);
        }
        let index =
            ff_index_search_timestamp(&self.seek_entries, self.seek_nb, timestamp, seek_flags);
        if index < 0 || index >= self.seek_nb {
            return Err(-1);
        }
        let e = self.seek_entries[index as usize];
        match io.avio_seek(e.pos, 0) {
            Ok(pos) if pos >= 0 => {
                self.pos = e.pos.max(0) as usize;
                self.next_pts = e.timestamp;
                Ok(())
            }
            _ => Err(-1),
        }
    }

    /// The `AVStream`/`FFStream` fields `seek.c` reads, as a [`SeekContext`].
    /// The SEEKTABLE index (when `AVFMT_FLAG_FAST_SEEK` parsed it) is
    /// mirrored into stream 0; `data_offset` is the first-frame position.
    #[must_use]
    pub fn seek_context(&self, ctx: &AVFormatContext) -> SeekContext {
        let mut sc = SeekContext::new();
        sc.data_offset = self.data_offset;
        sc.url.clone_from(&ctx.url);
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut ss = SeekStream::new(i as i32);
            ss.time_base = st.time_base;
            ss.codec_type = st.codecpar.codec_type;
            ss.codec_id = st.codecpar.codec_id;
            ss.width = st.codecpar.width;
            ss.height = st.codecpar.height;
            ss.sample_rate = st.codecpar.sample_rate;
            ss.disposition = st.disposition;
            ss.discard = st.discard;
            ss.attached_pic = st.attached_pic.clone().unwrap_or_default();
            ss.pts_wrap_bits = st.pts_wrap_bits;
            if i == 0 {
                for e in self.seek_points() {
                    ss.index_entries.push(*e);
                }
                ss.nb_index_entries = ss.index_entries.len() as i32;
                ss.index_entries_allocated_size = if ss.index_entries.is_empty() {
                    0
                } else {
                    (ss.index_entries.len() * AV_INDEX_ENTRY_SIZE) as u32
                };
            }
            ss.probe_packets = sc.max_probe_packets;
            sc.streams.push(ss);
        }
        sc
    }

    /// `avformat_seek_file()` over the literal `seek.c` port with the FLAC
    /// demuxer vtable ([`crate::seek::FlacSeekFormat`]): `flac_seek` first,
    /// then `ff_seek_frame_binary()` driven by [`Self::read_timestamp`].
    /// On success the demuxer position/timestamp are resynchronised so the
    /// next [`InputFormat::read_packet`] resumes at the selected frame.
    pub fn seek_file(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        seek_flags: i32,
    ) -> Result<(), i32> {
        let mut sc = self.seek_context(ctx);
        let used_timestamp = {
            let mut avio = crate::seek::AvioSeek { io };
            let mut fmt = crate::seek::FlacSeekFormat {
                demux: self,
                ctx,
                used_timestamp: false,
            };
            let ret = avformat_seek_file(
                &mut sc,
                stream_index,
                min_ts,
                ts,
                max_ts,
                seek_flags,
                &mut avio,
                &mut fmt,
            );
            if ret < 0 {
                return Err(ret);
            }
            fmt.used_timestamp
        };
        self.pos = io.avio_tell().max(0) as usize;
        if used_timestamp {
            self.next_pts = sc.streams.first().map_or(0, |st| st.cur_dts);
        }
        Ok(())
    }
}

impl InputFormat for FlacDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }
    fn name(&self) -> &'static str {
        "flac"
    }
    fn long_name(&self) -> &'static str {
        "raw FLAC"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        // avformat_new_stream() at the top of flac_read_header: the audio
        // stream exists before any metadata block is parsed, so picture
        // streams always come after it.
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_FLAC;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        }

        // avformat_open_input(): for FF_INFMT_FLAG_ID3V2_AUTO formats
        // ff_id3v2_read_dict() consumes leading ID3v2 tags from the IO
        // context into si->id3v2_meta before read_header, collecting the
        // extra meta (APIC/CHAP/GEOB/PRIV). The bytes stay in `data` (the C
        // context keeps its absolute position after the strip) and parsing
        // starts at `start`.
        let start = id3v2_strip_len(&self.data);
        let extra_meta = if start > 0 {
            let mut id3v2_io = MemoryIo::from_slice(&self.data);
            crate::id3v2::id3v2_read_with_flags(
                &mut id3v2_io,
                ID3V2_DEFAULT_MAGIC,
                &mut ctx.id3v2_meta,
                0,
                ctx.flags,
            )
        } else {
            Vec::new()
        };

        let has_marker =
            self.data.len().saturating_sub(start) >= 4 && self.data[start..start + 4] == *b"fLaC";
        if has_marker {
            let first_frame_off = self.read_metadata(ctx, start)?;
            self.pos = first_frame_off;
            // reset_index_position(): seek point offsets are relative to the
            // first frame, the index stores absolute file positions.
            let head = first_frame_off as i64;
            let nb = self.seek_nb.max(0) as usize;
            for e in &mut self.seek_entries[..nb] {
                if i64::MAX - head < e.pos {
                    return Err(AVERROR_INVALIDDATA);
                }
                e.pos += head;
            }
            // ff_replaygain_export(st, s->metadata)
            self.replaygain = ff_replaygain_export(ctx.metadata.as_ref());
        } else {
            // "if fLaC marker is not found, assume there is no header":
            // marker = avio_rl32(s->pb) (consumed by the check above),
            // sample rate from sr_table, then avio_seek(s->pb, -4, SEEK_CUR).
            let marker = u32::from_le_bytes([
                probe_byte(&self.data, start),
                probe_byte(&self.data, start + 1),
                probe_byte(&self.data, start + 2),
                probe_byte(&self.data, start + 3),
            ]);
            let sample_rate = raw_frame_sample_rate(marker);
            if sample_rate != 0 {
                // avpriv_set_pts_info(st, 64, 1, sample_rate)
                avpriv_set_pts_info(&mut ctx.streams[0], 64, 1, sample_rate as u32);
            }
            self.pos = start;
        }

        // Stream parameters: STREAMINFO if present, else the first frame
        // header (upstream leaves them to the FLAC parser; the local demuxer
        // walks frames itself).
        let (mut sr, mut ch, mut bps) = match &self.info {
            Some(i) => (i.sample_rate, i.channels, i.bps),
            None => (0, 0, 0),
        };
        if self.info.is_none() {
            let from = self.pos.min(self.data.len());
            if let Some(fh) = peek_frame_header(&self.data[from..]) {
                sr = fh.sample_rate;
                ch = fh.channels;
                bps = fh.bps;
            }
        }
        if sr <= 0 || ch <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let st = &mut ctx.streams[0];
        st.codecpar.sample_rate = sr;
        // A VORBIS_COMMENT channel mask survives when it describes the same
        // channel count; otherwise the FLAC decoder's default layout wins.
        let tag_mask = st.codecpar.ch_layout.mask;
        st.codecpar.ch_layout.mask = if tag_mask != 0 && tag_mask.count_ones() as i32 == ch {
            tag_mask
        } else {
            default_mask(ch)
        };
        st.codecpar.ch_layout.nb_channels = ch;
        st.codecpar.bits_per_raw_sample = bps;
        st.codecpar.bits_per_coded_sample = bps;
        st.codecpar.format = if bps <= 16 {
            rustmpeg_util::AV_SAMPLE_FMT_S16P
        } else {
            rustmpeg_util::AV_SAMPLE_FMT_S32P
        };
        // The time base is set by the STREAMINFO branch (avpriv_set_pts_info)
        // or by the raw-frame sr_table above; upstream never overrides it
        // here.
        st.start_time = 0;
        if let Some(i) = &self.info {
            if i.total_samples > 0 {
                st.duration = i.total_samples;
                ctx.duration = i.total_samples * 1_000_000 / sr as i64;
            }
        }
        // avformat_open_input() after read_header: the ID3v2 tags are used
        // only when the demuxer produced no metadata of its own, otherwise
        // they are discarded (av_dict_free).
        if ctx.metadata.is_none() {
            ctx.metadata = ctx.id3v2_meta.take();
        } else {
            ctx.id3v2_meta = None;
        }
        // avformat_open_input() then processes the extra meta collected by
        // ff_id3v2_read_dict(): ff_id3v2_parse_apic(), ff_id3v2_parse_chapters()
        // and ff_id3v2_parse_priv() (in that order, regardless of whether the
        // ID3v2 metadata itself was discarded).
        crate::id3v2::parse_apic(ctx, &extra_meta)?;
        crate::id3v2::parse_chapters_with_state(ctx, &mut self.chapter_state, &extra_meta)?;
        crate::id3v2::parse_priv(ctx, &extra_meta);
        ctx.format_name = "flac".to_string();
        ctx.start_time = 0;
        // avformat_open_input(): s->data_offset = avio_tell(s->pb) after
        // read_header (the first audio frame, or the first raw frame).
        self.data_offset = self.pos as i64;
        self.started = true;
        Ok(())
    }

    /// `flac_seek`: only with a SEEKTABLE index and `AVFMT_FLAG_FAST_SEEK`.
    /// The local signature only carries the byte-seek bit of the C flags;
    /// [`Self::read_seek_flags`] accepts the full C flags
    /// (`AVSEEK_FLAG_BACKWARD` included).
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let seek_flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.read_seek_flags(ctx, io, ts, seek_flags)
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        // sync-scan to next frame (tolerates padding between frames)
        let mut start = self.pos;
        loop {
            if start.saturating_add(2) > self.data.len() {
                return Err(AVERROR_EOF);
            }
            if self.data[start] == 0xFF && (self.data[start + 1] & 0xFE) == 0xF8 {
                break;
            }
            start += 1;
        }
        let (info_bps, info_sr) = match &self.info {
            Some(i) => (i.bps, i.sample_rate),
            None => (0, 0),
        };
        let (len, blocksize) = frame_len(&self.data[start..], info_bps, info_sr).ok_or(AVERROR_INVALIDDATA)?;
        if len == 0 || start + len > self.data.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&self.data[start..start + len]);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = blocksize;
        pkt.pos = start as i64;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first_mut() {
            pkt.time_base = st.time_base;
        }
        self.next_pts += blocksize;
        self.pos = start + len;
        Ok(pkt)
    }
}

/// `flac_channel_layouts[]` of `libavcodec/flac.c` (`ff_flac_set_channel_layout`),
/// the layout the FLAC decoder installs when the stream carries no channel
/// mask tag: MONO, STEREO, SURROUND, QUAD, 5POINT0, 5POINT1, 6POINT1, 7POINT1.
/// Note `AV_CHANNEL_LAYOUT_5POINT0` is the *side* layout (0x607), not
/// `5POINT0_BACK` (0x37) - verified against ffprobe 9.1 on multichannel FLAC.
fn default_mask(ch: i32) -> u64 {
    match ch {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x607,
        6 => 0x60F,
        7 => 0x70F,
        8 => 0x63F,
        _ => 0,
    }
}

/// Header-only peek (for raw streams without STREAMINFO).
pub struct FrameHeader {
    pub blocksize: i64,
    pub sample_rate: i32,
    pub channels: i32,
    pub ch_mode: i32,
    pub bps: i32,
}

fn read_utf8_number(gb: &mut GetBitContext) -> Result<i64, i32> {
    // Literal GET_UTF8 (libavutil/common.h)
    let mut val = gb.get_bits(8);
    let mut top = (val & 128) >> 1;
    if (val & 0xC0) == 0x80 || val >= 0xFE {
        return Err(AVERROR_INVALIDDATA);
    }
    while val & top != 0 {
        let tmp = (gb.get_bits(8) as u32).wrapping_sub(128);
        if tmp >> 6 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        val = (val << 6).wrapping_add(tmp);
        top <<= 5;
    }
    Ok((val & ((top << 1).wrapping_sub(1))) as i64)
}

const BPS_TABLE: [i32; 8] = [0, 8, 12, 0, 16, 20, 24, 32];

fn parse_header(gb: &mut GetBitContext, info_bps: i32, info_sr: i32, info_ch: i32) -> Result<FrameHeader, i32> {
    if gb.get_bits(15) & 0x7FFF != 0x7FFC {
        return Err(AVERROR_INVALIDDATA);
    }
    let _var = gb.get_bits1();
    let bs_code = gb.get_bits(4) as i32;
    let sr_code = gb.get_bits(4) as i32;
    let ch_assign = gb.get_bits(4) as i32;
    let (channels, ch_mode) = if ch_assign < 8 {
        (ch_assign + 1, 0)
    } else if ch_assign < 11 {
        (2, ch_assign - 7)
    } else {
        return Err(AVERROR_INVALIDDATA);
    };
    let bps_code = gb.get_bits(3) as i32;
    if bps_code == 3 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut bps = BPS_TABLE[bps_code as usize];
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let _ = read_utf8_number(gb)?;
    let blocksize: i64 = match bs_code {
        0 => return Err(AVERROR_INVALIDDATA),
        1 => 192,
        2 => 576,
        3 => 1152,
        4 => 2304,
        5 => 4608,
        6 => gb.get_bits(8) as i64 + 1,
        7 => gb.get_bits(16) as i64 + 1,
        8 => 256,
        9 => 512,
        10 => 1024,
        11 => 2048,
        12 => 4096,
        13 => 8192,
        14 => 16384,
        15 => 32768,
        _ => return Err(AVERROR_INVALIDDATA),
    };
    let mut sr = match sr_code {
        0 => info_sr,
        1 => 88200,
        2 => 176400,
        3 => 192000,
        4 => 8000,
        5 => 16000,
        6 => 22050,
        7 => 24000,
        8 => 32000,
        9 => 44100,
        10 => 48000,
        11 => 96000,
        12 => gb.get_bits(8) as i32 * 1000,
        13 => gb.get_bits(16) as i32,
        14 => gb.get_bits(16) as i32 * 10,
        _ => return Err(AVERROR_INVALIDDATA),
    };
    if sr == 0 {
        sr = info_sr;
    }
    let _ = info_ch;
    let _crc8 = gb.get_bits(8);
    if bps == 0 {
        bps = info_bps;
    }
    if bps == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(FrameHeader {
        blocksize,
        sample_rate: sr,
        channels,
        ch_mode,
        bps,
    })
}

fn peek_frame_header(data: &[u8]) -> Option<FrameHeader> {
    let mut gb = GetBitContext::init_get_bits(data);
    parse_header(&mut gb, 0, 0, 0).ok()
}

/// Bit-walk of one subframe (mirrors decoder reads; values discarded).
fn walk_subframe(gb: &mut GetBitContext, blocksize: i64, mut bps: i32, ch_mode: i32, ch: i32) -> Result<(), i32> {
    if ch == 0 && ch_mode == 2 {
        bps += 1;
    }
    if ch == 1 && (ch_mode == 1 || ch_mode == 3) {
        bps += 1;
    }
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let typ = gb.get_bits(6) as i32;
    if gb.get_bits1() != 0 {
        let mut cnt = 0i32;
        while gb.get_bits1() != 0 {
            cnt += 1;
            if cnt > 32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        bps -= cnt + 1;
        if bps < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let wide = bps >= 33;
    let sb = if wide { 33 } else { bps };
    match typ {
        0 => {
            gb.skip_bits(sb);
        }
        1 => {
            for _ in 0..blocksize {
                gb.skip_bits(sb);
            }
        }
        8..=12 => {
            let order = (typ & !0x8) as i64;
            for _ in 0..order {
                gb.skip_bits(sb);
            }
            walk_residuals(gb, blocksize, order as usize)?;
        }
        _ if typ >= 32 => {
            let order = ((typ & !0x20) + 1) as i64;
            for _ in 0..order {
                gb.skip_bits(sb);
            }
            let coeff_prec = gb.get_bits(4) as i32 + 1;
            if coeff_prec == 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _qlevel = gb.get_sbits(5);
            for _ in 0..order {
                gb.skip_bits(coeff_prec);
            }
            walk_residuals(gb, blocksize, order as usize)?;
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

fn walk_residuals(gb: &mut GetBitContext, blocksize: i64, pred_order: usize) -> Result<(), i32> {
    let method = gb.get_bits(2);
    let rice_order = gb.get_bits(4) as usize;
    if method > 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let samples = (blocksize as usize) >> rice_order;
    if (samples << rice_order) != blocksize as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    if pred_order > samples {
        return Err(AVERROR_INVALIDDATA);
    }
    let rice_bits = 4 + method;
    let esc = (1u32 << rice_bits) - 1;
    let mut idx = pred_order;
    for part in 0..(1usize << rice_order) {
        let tmp = gb.get_bits(rice_bits as i32);
        let end = if part == 0 { samples } else { idx + samples };
        if tmp == esc {
            let bits = gb.get_bits(5) as i32;
            while idx < end {
                gb.skip_bits(bits);
                idx += 1;
            }
        } else {
            while idx < end {
                walk_golomb(gb, tmp as i32)?;
                idx += 1;
            }
        }
    }
    Ok(())
}

fn walk_golomb(gb: &mut GetBitContext, k: i32) -> Result<(), i32> {
    // Mirror get_sr_golomb_flac consumption incl. escape semantics.
    let limit = if k > 1 { (i32::MAX >> (k - 1)) + 2 } else { i32::MAX };
    let mut i = 0i32;
    while i < limit && gb.get_bits1() == 0 && gb.bits_left() > 0 {
        i += 1;
    }
    if i < limit - 1 {
        if k > 0 {
            gb.skip_bits(k);
        }
    } else if i == limit - 1 {
        gb.skip_bits1();
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `(frame byte length, blocksize)` for the frame at `data[0..]`, or None
/// when the frame bits are invalid/incomplete.
pub fn frame_len(data: &[u8], info_bps: i32, info_sr: i32) -> Option<(usize, i64)> {
    let mut gb = GetBitContext::init_get_bits(data);
    let fh = parse_header(&mut gb, info_bps, info_sr, 0).ok()?;
    for ch in 0..fh.channels {
        walk_subframe(&mut gb, fh.blocksize, fh.bps, fh.ch_mode, ch).ok()?;
    }
    gb.align_get_bits();
    let _crc16 = gb.get_bits(16);
    let consumed = ((gb.get_bits_count() + 7) / 8) as usize;
    if consumed == 0 || consumed > data.len() {
        return None;
    }
    let _ = AV_NOPTS_VALUE;
    Some((consumed, fh.blocksize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn probe_scores() {
        // fLaC + STREAMINFO(34) with plausible block sizes and rate -> MAX.
        let si = streaminfo_body();
        let mut v = b"fLaC".to_vec();
        v.push(0x80);
        v.extend_from_slice(&[0, 0, 34]);
        v.extend_from_slice(&si);
        assert_eq!(FlacDemuxer::probe_bytes(&v), 100);

        // Each STREAMINFO check failure drops to AVPROBE_SCORE_EXTENSION.
        let base = v.clone();
        let mut bad = base.clone();
        bad[5..8].copy_from_slice(&[0, 0, 33]); // size != FLAC_STREAMINFO_SIZE
        assert_eq!(FlacDemuxer::probe_bytes(&bad), 50);
        let mut bad = base.clone();
        bad[8..10].copy_from_slice(&15u16.to_be_bytes()); // min_block_size < 16
        assert_eq!(FlacDemuxer::probe_bytes(&bad), 50);
        let mut bad = base.clone();
        bad[10..12].copy_from_slice(&1u16.to_be_bytes()); // max_block_size < min
        assert_eq!(FlacDemuxer::probe_bytes(&bad), 50);
        let mut bad = base.clone();
        bad[18..21].copy_from_slice(&[0, 0, 0]); // sample_rate == 0
        assert_eq!(FlacDemuxer::probe_bytes(&bad), 50);
        let mut bad = base.clone();
        bad[18..21].copy_from_slice(&[0xFF, 0xFF, 0xFF]); // 1048575 > 655350
        assert_eq!(FlacDemuxer::probe_bytes(&bad), 50);
        let mut bad = base.clone();
        bad[4] = 1; // type != STREAMINFO
        assert_eq!(FlacDemuxer::probe_bytes(&bad), 50);

        // The STREAMINFO checks need 4 + 4 + 13 bytes.
        assert_eq!(FlacDemuxer::probe_bytes(b"fLaC"), 0);
        assert_eq!(FlacDemuxer::probe_bytes(&v[..20]), 0);
        assert_eq!(FlacDemuxer::probe_bytes(b"RIFF...."), 0);

        // Raw frame sync: fixed header fields of bytes 2-3, score 13.
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x69, 0x08]), 13);
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF9, 0x69, 0x08]), 13);
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xFA, 0x69, 0x08]), 0); // not a sync
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x09, 0x08]), 0); // blocksize code 0
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x6F, 0x08]), 0); // sample rate code 15
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x69, 0xB8]), 0); // channel mode 11
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x69, 0x0E]), 0); // bps code 7
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x69, 0x09]), 0); // reserved bit
        // Truncated raw header: missing bytes read as probe padding zeros.
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8]), 0);
    }

    fn streaminfo_body() -> Vec<u8> {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&4096u16.to_be_bytes());
        b[2..4].copy_from_slice(&4096u16.to_be_bytes());
        let sr = 44100u32;
        b[10] = (sr >> 12) as u8;
        b[11] = ((sr >> 4) & 0xFF) as u8;
        b[12] = (((sr & 0xF) as u8) << 4) | (1 << 1) | 0; // stereo, 16 bps
        b[13] = 0xF0;
        b
    }

    fn flac_with(blocks: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut v = b"fLaC".to_vec();
        for (i, (typ, body)) in blocks.iter().enumerate() {
            v.push(if i + 1 == blocks.len() { 0x80 } else { 0 } | typ);
            let n = body.len();
            v.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
            v.extend_from_slice(body);
        }
        v
    }

    fn open(data: &[u8]) -> Result<AVFormatContext, i32> {
        let mut io = MemoryIo::from_slice(data);
        let mut demux = FlacDemuxer::new();
        let mut ctx = AVFormatContext::new("t.flac");
        demux.read_header(&mut ctx, &mut io)?;
        Ok(ctx)
    }

    #[test]
    fn metadata_error_paths() {
        let si = streaminfo_body();
        // Duplicate STREAMINFO.
        let data = flac_with(&[(0, si.clone()), (0, si.clone())]);
        assert_eq!(open(&data).err(), Some(AVERROR_INVALIDDATA));
        // STREAMINFO must be 34 bytes.
        let data = flac_with(&[(0, vec![0; 33])]);
        assert_eq!(open(&data).err(), Some(AVERROR_INVALIDDATA));
        // Unsupported block before STREAMINFO.
        let data = flac_with(&[(1, vec![0; 4]), (0, si.clone())]);
        assert_eq!(open(&data).err(), Some(AVERROR_INVALIDDATA));
        // VORBIS_COMMENT before STREAMINFO.
        let data = flac_with(&[(4, vec![0; 8]), (0, si.clone())]);
        assert_eq!(open(&data).err(), Some(AVERROR_INVALIDDATA));
        // A truncated 4-byte block header is EOF.
        let mut data = b"fLaC".to_vec();
        data.extend_from_slice(&[0, 0, 0]);
        assert_eq!(open(&data).err(), Some(AVERROR_EOF));
        // A truncated buffered block body is INVALIDDATA.
        let mut data = flac_with(&[(0, si.clone())]);
        data.truncate(data.len() - 4);
        assert_eq!(open(&data).err(), Some(AVERROR_INVALIDDATA));
    }

    #[test]
    fn picture_before_streaminfo_is_allowed() {
        // flac_picture.c runs even before STREAMINFO; the audio stream is
        // still created first by flac_read_header.
        let si = streaminfo_body();
        let mut pic = Vec::new();
        pic.extend_from_slice(&3u32.to_be_bytes()); // Cover (front)
        pic.extend_from_slice(&9u32.to_be_bytes());
        pic.extend_from_slice(b"image/png");
        pic.extend_from_slice(&0u32.to_be_bytes()); // description
        pic.extend_from_slice(&8u32.to_be_bytes()); // width
        pic.extend_from_slice(&8u32.to_be_bytes()); // height
        pic.extend_from_slice(&24u32.to_be_bytes()); // depth
        pic.extend_from_slice(&0u32.to_be_bytes()); // colors
        pic.extend_from_slice(&3u32.to_be_bytes()); // data length
        pic.extend_from_slice(&[0x89, b'P', b'N']); // not a full PNG signature
        let data = flac_with(&[(6, pic), (0, si)]);
        let ctx = open(&data).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLAC);
        assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(ctx.streams[1].codecpar.sample_rate, 0);
    }

    #[test]
    fn truncated_unsupported_block_is_tolerated() {
        // Last metadata block: avio_skip() seeks past EOF, metadata_last ends
        // the loop and flac_read_header returns 0 (avio_tell is past EOF).
        let si = streaminfo_body();
        let mut data = flac_with(&[(0, si), (2, vec![0; 2])]);
        let n = data.len();
        data.truncate(n - 2); // APPLICATION body short
        let ctx = open(&data).unwrap();
        assert_eq!(ctx.streams.len(), 1);
    }

    #[test]
    fn truncated_unsupported_block_not_last_is_eof() {
        // Same truncated APPLICATION block, but not the last one: the seek
        // succeeds past EOF and the next 4-byte header read fails with
        // AVERROR_EOF (oracle: ffprobe 9.1 reports "End of file").
        let si = streaminfo_body();
        let mut data = b"fLaC".to_vec();
        data.extend_from_slice(&[0x00, 0x00, 0x00, 0x22]); // STREAMINFO, not last
        data.extend_from_slice(&si);
        data.extend_from_slice(&[0x02, 0x00, 0x00, 0x64]); // APPLICATION, not last
        data.extend_from_slice(&[0xAA, 0xBB]);
        assert_eq!(open(&data).err(), Some(AVERROR_EOF));
    }

    fn syncsafe(n: usize) -> [u8; 4] {
        [
            ((n >> 21) & 0x7F) as u8,
            ((n >> 14) & 0x7F) as u8,
            ((n >> 7) & 0x7F) as u8,
            (n & 0x7F) as u8,
        ]
    }

    /// ID3v2 tag with `body` (a v2.4 footer is appended when `footer`).
    fn id3_tag(version: u8, flags: u8, body: &[u8], footer: bool) -> Vec<u8> {
        let mut v = b"ID3".to_vec();
        v.extend_from_slice(&[version, 0, flags]);
        v.extend_from_slice(&syncsafe(body.len()));
        v.extend_from_slice(body);
        if footer {
            v.extend_from_slice(b"3DI");
            v.extend_from_slice(&[version, 0, flags]);
            v.extend_from_slice(&syncsafe(body.len()));
        }
        v
    }

    #[test]
    fn id3v2_prefix_is_stripped() {
        let flac = flac_with(&[(0, streaminfo_body())]);
        let tag = id3_tag(3, 0, &[1, 2, 3, 4], false);
        let mut data = tag.clone();
        data.extend_from_slice(&flac);
        let ctx = open(&data).unwrap();
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 44100);

        // Consecutive tags are all consumed; a v2.4 footer counts (+10).
        let tag2 = id3_tag(4, 0x10, &[5, 6], true);
        let mut data = tag.clone();
        data.extend_from_slice(&tag2);
        data.extend_from_slice(&flac);
        assert_eq!(id3v2_strip_len(&data), tag.len() + tag2.len());

        // No ID3v2: nothing consumed.
        assert_eq!(id3v2_strip_len(&flac), 0);

        // ff_id3v2_match() rejects a 0xFF version byte or a non-syncsafe size.
        let mut bad = id3_tag(3, 0, &[1], false);
        bad[3] = 0xFF;
        assert_eq!(id3v2_strip_len(&bad), 0);
        let mut bad = id3_tag(3, 0, &[1], false);
        bad[9] = 0x80;
        assert_eq!(id3v2_strip_len(&bad), 0);

        // A tag longer than the file: the C context is seeked past EOF and
        // flac_read_header then reads EOF (the local demuxer reports the
        // missing stream parameters as INVALIDDATA).
        let mut data = id3_tag(3, 0, &[0; 8], false);
        data.truncate(12);
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = FlacDemuxer::new();
        let mut ctx = AVFormatContext::new("t.flac");
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn sr_table_matches_flacdec() {
        // sr_table * 50: codes 12-15 (and 0) leave the time base unset.
        let expected = [
            0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000, 0, 0,
            0, 0,
        ];
        for (code, rate) in expected.iter().enumerate() {
            // marker = avio_rl32(): byte 2 holds the sample rate code in its
            // low nibble.
            let marker = (0x08u32 << 24) | ((code as u32) << 16) | (0xF8 << 8) | 0xFF;
            assert_eq!(raw_frame_sample_rate(marker), *rate, "sample rate code {code}");
        }
    }

    #[test]
    fn id3v2_metadata_merge_rule() {
        use rustmpeg_util::opt::av_dict_set;

        let dict = |k: &str, v: &str| {
            let mut m = None;
            av_dict_set(&mut m, Some(k), Some(v), 0);
            m
        };
        let read = |data: &[u8], ctx: &mut AVFormatContext| {
            let mut io = MemoryIo::from_slice(data);
            FlacDemuxer::new().read_header(ctx, &mut io).unwrap();
        };

        // No demuxer metadata: id3v2_meta becomes the format metadata.
        let flac = flac_with(&[(0, streaminfo_body())]);
        let mut ctx = AVFormatContext::new("t.flac");
        ctx.id3v2_meta = dict("title", "ID3");
        read(&flac, &mut ctx);
        assert_eq!(
            ctx.metadata
                .as_ref()
                .unwrap()
                .get("title", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("ID3")
        );
        assert!(ctx.id3v2_meta.is_none());

        // A VORBIS_COMMENT with no entries leaves metadata NULL in C, so the
        // ID3v2 tags are still used.
        let mut vc0 = Vec::new();
        vc0.extend_from_slice(&0u32.to_le_bytes()); // vendor length
        vc0.extend_from_slice(&0u32.to_le_bytes()); // no comments
        let empty_comment = flac_with(&[(0, streaminfo_body()), (4, vc0)]);
        let mut ctx = AVFormatContext::new("t.flac");
        ctx.id3v2_meta = dict("title", "ID3");
        read(&empty_comment, &mut ctx);
        assert!(ctx.metadata.as_ref().unwrap().get("title", None, 0).is_some());

        // Demuxer metadata wins: the ID3v2 tags are discarded
        // ("Discarding ID3 tags because more suitable tags were found.").
        let mut vc = Vec::new();
        vc.extend_from_slice(&0u32.to_le_bytes());
        vc.extend_from_slice(&1u32.to_le_bytes());
        let c = b"artist=flac";
        vc.extend_from_slice(&(c.len() as u32).to_le_bytes());
        vc.extend_from_slice(c);
        let tagged = flac_with(&[(0, streaminfo_body()), (4, vc)]);
        let mut ctx = AVFormatContext::new("t.flac");
        ctx.id3v2_meta = dict("title", "ID3");
        read(&tagged, &mut ctx);
        let md = ctx.metadata.as_ref().unwrap();
        assert!(md.get("title", None, 0).is_none());
        assert_eq!(md.get("artist", None, 0).unwrap().value.as_deref(), Some("flac"));
        assert!(ctx.id3v2_meta.is_none());
    }
}
