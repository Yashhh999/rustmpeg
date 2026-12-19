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
//! * The local `AVStream` has no `index_entries`/`attached_pic`, so the
//!   SEEKTABLE index lives on [`FlacDemuxer`] and picture payloads go to
//!   `codecpar.extradata` (see [`crate::picture`]).
//! * ReplayGain is exposed as [`FlacDemuxer::replaygain`] instead of
//!   `AV_PKT_DATA_REPLAYGAIN` coded side data.
//! * `AVFormatContext.event_flags` (`AVFMT_EVENT_FLAG_METADATA_UPDATED`) is
//!   not modelled.
//! * ID3v2 tag stripping before `read_header` (`FF_INFMT_FLAG_ID3V2_AUTO`)
//!   and the raw-frame `sr_table` time base are not ported; a file without
//!   the `fLaC` marker is handled by peeking its first frame header.
//! * [`FlacDemuxer::probe_bytes`] is the crate's documented heuristic, not
//!   the full 9.1 `flac_probe` checks.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{flags, InputFormat, AVFormatContext};
use rustmpeg_format_core::replaygain::{ff_replaygain_export, AVReplayGain};
use rustmpeg_format_core::seek::{ff_index_search_timestamp, AVIndexEntry};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, AV_NOPTS_VALUE};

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

#[derive(Debug)]
pub struct FlacDemuxer {
    data: Vec<u8>,
    pos: usize,
    info: Option<FlacStreamInfo>,
    /// STREAMINFO 34-byte body (codecpar extradata convention of our decoder:
    /// upstream stores "fLaC"+blockhdr+body (42B); our decoder's `open`
    /// expects the bare body, so we expose the bare body here).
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
        }
    }
}

impl FlacDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Probe score mirroring `flac_probe`: `fLaC` magic with a STREAMINFO
    /// block header (type 0, size 34) scores AVPROBE_SCORE_MAX; a bare
    /// frame sync scores lower (50).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() >= 12 && &data[0..4] == b"fLaC" {
            let typ = data[4] & 0x7F;
            let size = ((data[5] as usize) << 16) | ((data[6] as usize) << 8) | data[7] as usize;
            if typ == 0 && size == 34usize {
                return 100;
            }
            return 50;
        }
        if data.len() >= 2 && data[0] == 0xFF && (data[1] & 0xFE) == 0xF8 {
            return 50;
        }
        0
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

    /// `flac_read_header`'s metadata loop. The audio stream already exists
    /// (upstream creates it first), so blocks are processed in file order
    /// exactly like the C switch. Returns the offset of the first audio
    /// frame (= `avio_tell(s->pb)` at the end).
    fn read_metadata(&mut self, ctx: &mut AVFormatContext) -> Result<usize, i32> {
        // Borrow the file bytes independently of `&mut self` while the
        // block handlers mutate the demuxer state.
        let d = std::mem::take(&mut self.data);
        let r = self.read_metadata_inner(ctx, &d);
        self.data = d;
        r
    }

    fn read_metadata_inner(&mut self, ctx: &mut AVFormatContext, d: &[u8]) -> Result<usize, i32> {
        let mut pos = 4usize; // after the fLaC marker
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
                // Buffered types fail ffio_read_size with INVALIDDATA; the
                // others are skipped with avio_skip, whose partial success is
                // tolerated (the next loop sees EOF) - but the STREAMINFO
                // check still runs in the same C iteration.
                if buffered || !found_streaminfo {
                    return Err(AVERROR_INVALIDDATA);
                }
                return Ok(d.len());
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
                            st.time_base = AVRational::new(1, i.sample_rate);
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

        let has_marker = self.data.len() >= 4 && self.data[0..4] == *b"fLaC";
        if has_marker {
            let first_frame_off = self.read_metadata(ctx)?;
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
            // "if fLaC marker is not found, assume there is no header"
            self.pos = 0;
        }

        // Stream parameters: STREAMINFO if present, else the first frame
        // header (upstream leaves them to the FLAC parser; the local demuxer
        // walks frames itself).
        let (mut sr, mut ch, mut bps) = match &self.info {
            Some(i) => (i.sample_rate, i.channels, i.bps),
            None => (0, 0, 0),
        };
        if self.info.is_none() {
            if let Some(fh) = peek_frame_header(&self.data[self.pos..]) {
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
        st.time_base = rustmpeg_util::AVRational::new(1, sr);
        st.start_time = 0;
        if let Some(i) = &self.info {
            if i.total_samples > 0 {
                st.duration = i.total_samples;
                ctx.duration = i.total_samples * 1_000_000 / sr as i64;
            }
        }
        ctx.format_name = "flac".to_string();
        ctx.start_time = 0;
        self.started = true;
        Ok(())
    }

    /// `flac_seek`: only with a SEEKTABLE index and `AVFMT_FLAG_FAST_SEEK`.
    /// The local signature only carries the byte-seek bit of the C flags;
    /// `AVSEEK_FLAG_BACKWARD` has no counterpart here.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if !self.found_seektable || ctx.flags & flags::FAST_SEEK == 0 {
            return Err(-1);
        }
        let seek_flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        let index = ff_index_search_timestamp(&self.seek_entries, self.seek_nb, ts, seek_flags);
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

fn default_mask(ch: i32) -> u64 {
    match ch {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x13F,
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
        let mut v = Vec::new();
        v.extend_from_slice(b"fLaC");
        v.push(0x80);
        v.extend_from_slice(&[0, 0, 34]);
        v.resize(4 + 4 + 34, 0);
        assert_eq!(FlacDemuxer::probe_bytes(&v), 100);
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x69]), 50);
        assert_eq!(FlacDemuxer::probe_bytes(b"RIFF...."), 0);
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
        // avio_skip() partial success, then EOF: flac_read_header returns 0.
        let si = streaminfo_body();
        let mut data = flac_with(&[(0, si), (2, vec![0; 2])]);
        let n = data.len();
        data.truncate(n - 2); // APPLICATION body short
        let ctx = open(&data).unwrap();
        assert_eq!(ctx.streams.len(), 1);
    }
}
