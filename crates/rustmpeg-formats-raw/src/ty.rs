//! TiVo TY Stream demuxer - port of `libavformat/ty.c` (`ff_ty_demuxer`,
//! FFmpeg release/9.1).
//!
//! A TiVo recording is a sequence of 128 KiB chunks. The first chunk is a
//! "master" chunk whose first 12 bytes are the probe signature
//! `f5 46 7a bd | 00 00 00 02 | 00 02 00 00` (TIVO_PES_FILEID, 2,
//! CHUNK_SIZE); it is skipped when reading. Every following chunk starts
//! with a 4-byte header (record count, 8-bit, or 16-bit when byte 3 has
//! 0x80 set, plus SEQ bytes) followed by `num_recs` 16-byte record
//! headers and the record payloads.
//!
//! Each record header is
//!
//! ```text
//! [0]     rec_size bits 19..12 (bit 7 set => extended record, rec_size 0)
//! [1]     rec_size bits 11..4
//! [2]     rec_size bits 3..0 (high nibble) | subrec_type (low nibble)
//! [3]     rec_type (0xe0 video, 0xc0 audio, 0x01/0x02/0x03/0x05 skipped)
//! [4..8)  unused
//! [8..16) ty_pts (big-endian u64)
//! ```
//!
//! `analyze_chunk` (run on up to `CHUNK_PEEK_COUNT` = 3 chunks in
//! `read_header`) classifies the recording: subrec 0x6 + rec_type 0xe0
//! => Series 1, subrec 0xb + 0xe0 => Series 2; subrec 0x9 + 0xc0 => AC-3
//! audio (DTiVo), subrec 0x3 + 0xc0 => MPEG audio. For MPEG audio the PTS
//! offset (SA = 9, DTiVo = 6) is found by inspecting the first 0x3c0
//! record's PES header (SA PES has the 0x80 marker bits at byte 6, DTiVo
//! starts the PTS there). `read_header` then creates the MPEG-2 video
//! stream and the MP2/AC-3 audio stream, both with time base 1/90000, and
//! rewinds the input.
//!
//! `read_packet` walks the record headers of the current chunk. Video
//! records (0xe0) may carry a PES header (`00 00 01 e0`, PTS at offset 9)
//! which is stripped; subrec 0x6 is a bare S1 PTS record, subrec 0x2 a
//! continuation block. Audio records (0xc0) are handled per subrec type
//! (2 continuation, 3 MPEG with PES, 4 SA bare, 9 DTiVo AC-3 with PES);
//! `check_sync_pes` strips the audio PES header (11 bytes S1 MPEG, 16 S2
//! MPEG, 14 AC-3) and extracts the PTS, buffering partial headers across
//! records. S2 AC-3 packets get the 2 trailing padding bytes trimmed.
//!
//! Not modelled by the local traits: `need_parsing =
//! AVSTREAM_PARSE_FULL_RAW` (the oracle tests run ffprobe with
//! `-fflags +noparse`), `AVFMT_TS_DISCONT`, the `ty,ty+` extensions,
//! `av_freep`/ENOMEM (Rust allocation is infallible), and `read_close`
//! (mapped to `read_trailer`). `AVIOContext.eof_reached` is tracked as a
//! sticky `eof` flag set by short reads/errors and cleared by successful
//! seeks, matching C.
//!
//! Upstream quirks kept literal: `av_new_packet` resets every packet
//! field, so the `pkt->pts` written in the audio continuation path
//! (subrec 2) is discarded before the packet is returned; the S1
//! `pes_length` of 11 strips fewer bytes than the 14-byte SA PES header
//! (the PTS tail stays in the payload); `find_es_header` reads up to 8
//! bytes, which in C reaches the zeroed `AV_INPUT_BUFFER_PADDING_SIZE`
//! tail of a packet (a bounds-checked slice is equivalent here because
//! none of the three start codes can match across zero padding); and the
//! `check_sync_pes` memmove over-reads into that padding (modelled with
//! `Vec::drain`, which yields the same visible bytes).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce,
};

/// `SERIES1_PES_LENGTH`: length of the audio PES header on Series 1.
pub const SERIES1_PES_LENGTH: i32 = 11;
/// `SERIES2_PES_LENGTH`: length of the audio PES header on Series 2.
pub const SERIES2_PES_LENGTH: i32 = 16;
/// `AC3_PES_LENGTH`: length of the audio PES header for AC-3.
pub const AC3_PES_LENGTH: i32 = 14;
/// `VIDEO_PES_LENGTH`: length of the video PES header.
pub const VIDEO_PES_LENGTH: i32 = 16;
/// `DTIVO_PTS_OFFSET`: offset into the PES for the MPEG PTS on DTiVo.
pub const DTIVO_PTS_OFFSET: i32 = 6;
/// `SA_PTS_OFFSET`: offset into the PES for the MPEG PTS on SA.
pub const SA_PTS_OFFSET: i32 = 9;
/// `AC3_PTS_OFFSET`: offset into the PES for the AC-3 PTS on DTiVo.
pub const AC3_PTS_OFFSET: i32 = 9;
/// `VIDEO_PTS_OFFSET`: offset into the PES for the video PTS on all.
pub const VIDEO_PTS_OFFSET: i32 = 9;
/// `AC3_PKT_LENGTH`: size of TiVo AC-3 packets (without PES header).
pub const AC3_PKT_LENGTH: usize = 1536;
/// `TIVO_PES_FILEID`.
pub const TIVO_PES_FILEID: u32 = 0xf546_7abd;
/// `CHUNK_SIZE`.
pub const CHUNK_SIZE: usize = 128 * 1024;
/// `CHUNK_PEEK_COUNT`: number of chunks to probe.
pub const CHUNK_PEEK_COUNT: i32 = 3;
/// `VIDEO_ID` (mpeg.h).
pub const VIDEO_ID: u8 = 0xe0;
/// `AUDIO_ID` (mpeg.h).
pub const AUDIO_ID: u8 = 0xc0;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `ty_VideoPacket`.
const TY_VIDEO_PACKET: [u8; 4] = [0x00, 0x00, 0x01, 0xe0];
/// `ty_MPEGAudioPacket`.
const TY_MPEG_AUDIO_PACKET: [u8; 4] = [0x00, 0x00, 0x01, 0xc0];
/// `ty_AC3AudioPacket`.
const TY_AC3_AUDIO_PACKET: [u8; 4] = [0x00, 0x00, 0x01, 0xbd];

/// `TiVo_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TivoType {
    #[default]
    Unknown,
    Sa,
    Dtivo,
}

/// `TiVo_series`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TivoSeries {
    #[default]
    Unknown,
    Series1,
    Series2,
}

/// `TiVo_audio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TivoAudio {
    #[default]
    Unknown,
    Ac3,
    Mpeg,
}

/// `TyRecHdr`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TyRecHdr {
    pub rec_size: i32,
    pub ex: [u8; 2],
    pub rec_type: u8,
    pub subrec_type: u8,
    pub ty_pts: u64,
}

/// `AV_RB32` on a slice (caller guarantees 4 readable bytes).
fn rb32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `ff_parse_pes_pts` (mpeg.h): extract a 33-bit PTS/DTS from a 5-byte
/// PES timestamp.
#[must_use]
pub fn parse_pes_pts(buf: &[u8]) -> i64 {
    let b = |i: usize| i64::from(buf.get(i).copied().unwrap_or(0));
    ((b(0) & 0x0e) << 29) | ((((b(1) << 8) | b(2)) >> 1) << 15) | (((b(3) << 8) | b(4)) >> 1)
}

/// `avpriv_set_pts_info(st, 64, num, den)`: the reduced time base, or the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `find_es_header`: first offset `< search_len` where `buffer` starts with
/// the 4-byte `header`, or -1. C reads up to `search_len + 3` bytes
/// unconditionally; a bounds-checked slice is equivalent here because the
/// three start codes cannot match across the zeroed packet padding that C
/// would read past a short buffer.
fn find_es_header(header: &[u8; 4], buffer: &[u8], search_len: usize) -> i32 {
    for count in 0..search_len {
        match buffer.get(count..count + 4) {
            Some(b) if b == header => return count as i32,
            Some(_) => {}
            None => break,
        }
    }
    -1
}

/// `parse_chunk_headers`: parse `num_recs` 16-byte record headers. C
/// returns NULL only on allocation failure (infallible in Rust).
pub fn parse_chunk_headers(buf: &[u8], num_recs: usize) -> Vec<TyRecHdr> {
    let mut hdrs = Vec::with_capacity(num_recs);
    for i in 0..num_recs {
        let rh = &buf[i * 16..i * 16 + 16];
        let mut h = TyRecHdr {
            rec_type: rh[3],
            subrec_type: rh[2] & 0x0f,
            ..TyRecHdr::default()
        };
        if rh[0] & 0x80 == 0x80 {
            // marker bit 2 set, so read extended data
            let b1 = ((rh[0] & 0x0f) << 4) | (rh[1] >> 4);
            let b2 = ((rh[1] & 0x0f) << 4) | (rh[2] >> 4);
            h.ex = [b1, b2];
            h.rec_size = 0;
            h.ty_pts = 0;
        } else {
            h.rec_size = ((((u32::from(rh[0]) << 8) | u32::from(rh[1])) << 4)
                | u32::from(rh[2] >> 4)) as i32;
            h.ty_pts = u64::from_be_bytes([
                rh[8], rh[9], rh[10], rh[11], rh[12], rh[13], rh[14], rh[15],
            ]);
        }
        hdrs.push(h);
    }
    hdrs
}

/// `avio_read` + C `AVIOContext.eof_reached` bookkeeping: a short read (or
/// error) sets the sticky EOF flag.
fn avio_read_tracked(eof: &mut bool, io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    match io.avio_read(buf) {
        Ok(n) => {
            if n < buf.len() {
                *eof = true;
            }
            Ok(n)
        }
        Err(e) => {
            *eof = true;
            Err(e)
        }
    }
}

/// `avio_seek`: clears the sticky EOF flag on success (the return value is
/// propagated; ty.c ignores it at the call sites).
fn avio_seek_tracked(
    eof: &mut bool,
    io: &mut dyn AvioRead,
    offset: i64,
    whence: i32,
) -> Result<i64, i32> {
    let r = io.avio_seek(offset, whence);
    if r.is_ok() {
        *eof = false;
    }
    r
}

/// `av_new_packet(pkt, size)` analogue: replace the payload and reset every
/// other field to the packet defaults (`get_packet_defaults`).
fn av_new_packet(pkt: &mut AVPacket, data: &[u8]) {
    *pkt = AVPacket::new(data);
}

/// `pkt->size = new_size`: C only shrinks the size, keeping the payload
/// prefix and every other field. The local AVPacket derives its size from
/// the buffer, so rebuild it and carry over the fields ty.c sets
/// (`stream_index`, `pts`); all others are already at the defaults.
fn pkt_truncate(pkt: &mut AVPacket, new_size: usize) {
    let data = pkt.data()[..new_size].to_vec();
    let stream_index = pkt.stream_index;
    let pts = pkt.pts;
    *pkt = AVPacket::new(&data);
    pkt.stream_index = stream_index;
    pkt.pts = pts;
}

/// `TYDemuxContext` (`ff_ty_demuxer` private data).
#[derive(Debug)]
pub struct TyDemuxer {
    cur_chunk: u32,
    cur_chunk_pos: usize,
    /// C `cur_pos`: declared but never used upstream.
    #[allow(dead_code)]
    cur_pos: i64,
    tivo_type: TivoType,
    tivo_series: TivoSeries,
    audio_type: TivoAudio,
    pes_length: i32,
    pts_offset: i32,
    pes_buffer: [u8; 20],
    pes_buf_cnt: i32,
    ac3_pkt_size: usize,
    last_ty_pts: u64,
    first_audio_pts: i64,
    last_audio_pts: i64,
    last_video_pts: i64,
    rec_hdrs: Option<Vec<TyRecHdr>>,
    cur_rec: i32,
    num_recs: i32,
    first_chunk: i32,
    chunk: [u8; CHUNK_SIZE],
    /// C `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl Default for TyDemuxer {
    fn default() -> Self {
        // C priv_data is av_mallocz'd: everything zero except the
        // AV_NOPTS_VALUE sentinels, which read_header installs.
        Self {
            cur_chunk: 0,
            cur_chunk_pos: 0,
            cur_pos: 0,
            tivo_type: TivoType::Unknown,
            tivo_series: TivoSeries::Unknown,
            audio_type: TivoAudio::Unknown,
            pes_length: 0,
            pts_offset: 0,
            pes_buffer: [0u8; 20],
            pes_buf_cnt: 0,
            ac3_pkt_size: 0,
            last_ty_pts: 0,
            first_audio_pts: 0,
            last_audio_pts: 0,
            last_video_pts: 0,
            rec_hdrs: None,
            cur_rec: 0,
            num_recs: 0,
            first_chunk: 0,
            chunk: [0u8; CHUNK_SIZE],
            eof: false,
        }
    }
}

impl TyDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ty_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut i = 0usize;
        while i + 12 < data.len() {
            if rb32(data, i) == TIVO_PES_FILEID
                && rb32(data, i + 4) == 0x02
                && rb32(data, i + 8) == CHUNK_SIZE as u32
            {
                return AVPROBE_SCORE_MAX;
            }
            i += CHUNK_SIZE;
        }
        0
    }

    /// `analyze_chunk`: classify the recording from one 128 KiB chunk.
    fn analyze_chunk(&mut self) -> i32 {
        // skip if it's a Part header
        if rb32(&self.chunk, 0) == TIVO_PES_FILEID {
            return 0;
        }

        // number of records in chunk (we ignore high order byte; rarely are
        // there > 256 chunks & we don't need that many anyway)
        let num_recs = self.chunk[0];
        if num_recs < 5 {
            // try again with the next chunk. Sometimes there are dead ones
            return 0;
        }

        // skip past rec count & SEQ bytes
        let hdrs = parse_chunk_headers(&self.chunk[4..], num_recs as usize);

        // scan headers.
        // 1. check video packets. Presence of 0x6e0 means S1.
        //    No 6e0 but have be0 means S2.
        // 2. probe for audio 0x9c0 vs 0x3c0 (AC3 vs Mpeg)
        //    If AC-3, then we have DTivo.
        //    If MPEG, search for PTS offset. This will determine SA vs. DTivo.
        let mut num_6e0 = 0i32;
        let mut num_be0 = 0i32;
        let mut num_9c0 = 0i32;
        let mut num_3c0 = 0i32;
        for h in &hdrs {
            match (u32::from(h.subrec_type) << 8) | u32::from(h.rec_type) {
                0x6e0 => num_6e0 += 1,
                0xbe0 => num_be0 += 1,
                0x3c0 => num_3c0 += 1,
                0x9c0 => num_9c0 += 1,
                _ => {}
            }
        }

        // set up our variables
        if num_6e0 > 0 {
            self.tivo_series = TivoSeries::Series1;
            self.pes_length = SERIES1_PES_LENGTH;
        } else if num_be0 > 0 {
            self.tivo_series = TivoSeries::Series2;
            self.pes_length = SERIES2_PES_LENGTH;
        }
        if num_9c0 > 0 {
            self.audio_type = TivoAudio::Ac3;
            self.tivo_type = TivoType::Dtivo;
            self.pts_offset = AC3_PTS_OFFSET;
            self.pes_length = AC3_PES_LENGTH;
        } else if num_3c0 > 0 {
            self.audio_type = TivoAudio::Mpeg;
        }

        // if tivo_type still unknown, we can check PTS location in MPEG
        // packets to determine tivo_type
        if self.tivo_type == TivoType::Unknown {
            let mut data_offset: u32 = 16 * u32::from(num_recs);

            for h in &hdrs {
                if data_offset + h.rec_size as u32 > CHUNK_SIZE as u32 {
                    break;
                }

                if (u32::from(h.subrec_type) << 8) | u32::from(h.rec_type) == 0x3c0
                    && h.rec_size > 15
                {
                    // first make sure we're aligned
                    let pes_offset = find_es_header(
                        &TY_MPEG_AUDIO_PACKET,
                        &self.chunk[4 + data_offset as usize..],
                        5,
                    );
                    if pes_offset >= 0 {
                        // pes found. on SA, PES has hdr data at offset 6, not PTS.
                        if self.chunk[4 + data_offset as usize + 6 + pes_offset as usize]
                            & 0x80
                            == 0x80
                        {
                            // S1SA or S2(any) Mpeg Audio (PES hdr, not a PTS start)
                            self.tivo_type = TivoType::Sa;
                            self.pts_offset = SA_PTS_OFFSET;
                        } else {
                            // S1DTivo or S2DTivo Mpeg Audio (PTS start)
                            self.tivo_type = TivoType::Dtivo;
                            self.pts_offset = DTIVO_PTS_OFFSET;
                        }
                        break;
                    }
                }
                data_offset += h.rec_size as u32;
            }
        }

        0
    }

    /// `get_chunk`: read the next 128 KiB chunk and parse its record
    /// headers. Master/part chunks are skipped (C recurses; a loop is
    /// equivalent).
    fn get_chunk(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        loop {
            // if we have left-over filler space from the last chunk, get that
            if self.eof {
                return Err(AVERROR_EOF);
            }

            // read the TY packet header
            let read_size: i32 = match avio_read_tracked(&mut self.eof, io, &mut self.chunk) {
                Ok(n) => n as i32,
                Err(e) => e,
            };
            self.cur_chunk += 1;

            if read_size < 4 || rb32(&self.chunk, 0) == 0 {
                return Err(AVERROR_EOF);
            }

            // check if it's a PART Header
            if rb32(&self.chunk, 0) == TIVO_PES_FILEID {
                // skip master chunk and read new chunk
                continue;
            }
            break;
        }

        // number of records in chunk (8- or 16-bit number)
        let num_recs: i32 = if self.chunk[3] & 0x80 != 0 {
            // 16 bit rec cnt
            ((u32::from(self.chunk[1]) << 8) + u32::from(self.chunk[0])) as i32
        } else {
            // 8 bit reclen - TiVo 1.3 format
            i32::from(self.chunk[0])
        };
        self.num_recs = num_recs;
        self.cur_rec = 0;
        self.first_chunk = 0;

        self.cur_chunk_pos = 4;

        // av_freep(&ty->rec_hdrs)
        self.rec_hdrs = None;

        if num_recs * 16 >= CHUNK_SIZE as i32 - 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.rec_hdrs = Some(parse_chunk_headers(&self.chunk[4..], num_recs as usize));
        self.cur_chunk_pos += 16 * num_recs as usize;

        Ok(())
    }

    /// `demux_video`: returns the C `got_packet` (0/1) or a negative
    /// AVERROR (swallowed by the caller's `ret <= 0` loop).
    fn demux_video(&mut self, rec: &TyRecHdr, pkt: &mut AVPacket) -> i32 {
        let subrec_type = rec.subrec_type;
        let rec_size = i64::from(rec.rec_size);
        let mut got_packet = 0;

        if subrec_type != 0x02 && subrec_type != 0x0c && subrec_type != 0x08 && rec_size > 7 {
            // get the PTS from this packet if it has one.
            // on S1, only 0x06 has PES.  On S2, however, most all do.
            // Do NOT Pass the PES Header to the MPEG2 codec
            let es_offset1 = find_es_header(
                &TY_VIDEO_PACKET,
                &self.chunk[self.cur_chunk_pos..],
                5,
            );
            if es_offset1 != -1 {
                if rec_size < i64::from(es_offset1) + i64::from(VIDEO_PTS_OFFSET) + 5 {
                    return AVERROR_INVALIDDATA;
                }

                let pes_off =
                    self.cur_chunk_pos + es_offset1 as usize + VIDEO_PTS_OFFSET as usize;
                self.last_video_pts = parse_pes_pts(&self.chunk[pes_off..]);
                if subrec_type != 0x06 {
                    // if we found a PES, and it's not type 6, then we're S2
                    // The packet will have video data (& other headers) so we
                    // chop out the PES header and send the rest
                    if rec_size >= i64::from(VIDEO_PES_LENGTH) + i64::from(es_offset1) {
                        let size = (rec_size
                            - i64::from(VIDEO_PES_LENGTH)
                            - i64::from(es_offset1)) as usize;

                        self.cur_chunk_pos +=
                            VIDEO_PES_LENGTH as usize + es_offset1 as usize;
                        let data = self.chunk
                            [self.cur_chunk_pos..self.cur_chunk_pos + size]
                            .to_vec();
                        self.cur_chunk_pos += size;
                        av_new_packet(pkt, &data);
                        pkt.stream_index = 0;
                        got_packet = 1;
                    } else {
                        // video rec type 0x%02x has short PES (%"PRId64" bytes)
                        // nuke this block; it's too short, but has PES marker
                        self.cur_chunk_pos += rec_size as usize;
                        return 0;
                    }
                }
            }
        }

        if subrec_type == 0x06 {
            // type 6 (S1 DTivo) has no data, so we're done
            self.cur_chunk_pos += rec_size as usize;
            return 0;
        }

        if got_packet == 0 {
            let size = rec.rec_size as usize;
            let data = self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + size].to_vec();
            self.cur_chunk_pos += size;
            av_new_packet(pkt, &data);
            pkt.stream_index = 0;
            got_packet = 1;
        }

        // if it's not a continue blk, then set PTS
        if subrec_type != 0x02 {
            if subrec_type == 0x0c && pkt.size() >= 6 {
                pkt.make_writable()[5] |= 0x08;
            }
            if subrec_type == 0x07 {
                self.last_ty_pts = rec.ty_pts;
            } else {
                // yes I know this is a cheap hack.  It's the timestamp
                // used for display and skipping fwd/back, so it
                // doesn't have to be accurate to the millisecond.
                // I adjust it here by roughly one 1/30 sec.  Yes it
                // will be slightly off for UK streams, but it's OK.
                self.last_ty_pts = self.last_ty_pts.wrapping_add(35_000_000);
                //ty->last_ty_pts += 33366667;
            }
            // set PTS for this block before we send
            if self.last_video_pts > AV_NOPTS_VALUE {
                pkt.pts = self.last_video_pts;
                // PTS gets used ONCE.
                // Any subsequent frames we get BEFORE next PES
                // header will have their PTS computed in the codec
                self.last_video_pts = AV_NOPTS_VALUE;
            }
        }

        got_packet
    }

    /// `check_sync_pes`: returns 0 (full PES header present, PTS extracted
    /// and header stripped), 1 (partial PES header at `offset > 0`, packet
    /// truncated) or -1 (no packet).
    fn check_sync_pes(&mut self, pkt: &mut AVPacket, offset: i32, rec_len: i32) -> i32 {
        if offset < 0 || offset + self.pes_length > rec_len {
            // entire PES header not present
            if offset < 0 {
                // no header found, fake some 00's (this works, believe me)
                self.pes_buffer[..4].fill(0);
                self.pes_buf_cnt = 4;
                return -1;
            }
            // copy the partial pes header we found
            let n = (rec_len - offset) as usize;
            let off = offset as usize;
            self.pes_buffer[..n].copy_from_slice(&pkt.data()[off..off + n]);
            self.pes_buf_cnt = rec_len - offset;

            if offset > 0 {
                // PES Header was found, but not complete, so trim the end of this record
                pkt_truncate(pkt, off);
                return 1;
            }
            return -1; // partial PES, no audio data
        }
        // full PES header present, extract PTS
        let pts_off = (offset + self.pts_offset) as usize;
        self.last_audio_pts = parse_pes_pts(&pkt.data()[pts_off..]);
        if self.first_audio_pts == AV_NOPTS_VALUE {
            self.first_audio_pts = self.last_audio_pts;
        }
        pkt.pts = self.last_audio_pts;
        // memmove(pkt->data + offset, pkt->data + offset + pes_length,
        //         rec_len - pes_length); pkt->size -= pes_length;
        // C's memmove over-reads into the zeroed packet padding; drain
        // yields the same visible bytes.
        let mut data = pkt.data().to_vec();
        let off = offset as usize;
        let plen = self.pes_length as usize;
        data.drain(off..off + plen);
        let stream_index = pkt.stream_index;
        *pkt = AVPacket::new(&data);
        pkt.stream_index = stream_index;
        pkt.pts = self.last_audio_pts;
        0
    }

    /// `demux_audio`: returns the C 0/1 (never negative: the only upstream
    /// error path is an infallible `av_new_packet`).
    fn demux_audio(&mut self, rec: &TyRecHdr, pkt: &mut AVPacket) -> i32 {
        let subrec_type = rec.subrec_type;
        let rec_size = i64::from(rec.rec_size);

        if subrec_type == 2 {
            let mut need: i64 = 0;
            // SA or DTiVo Audio Data, no PES (continued block)
            // ================================================

            // continue PES if previous was incomplete
            if self.pes_buf_cnt > 0 {
                need = i64::from(self.pes_length) - i64::from(self.pes_buf_cnt);

                // do we have enough data to complete?
                if need >= rec_size {
                    // don't have complete PES hdr; save what we have and return
                    let n = rec_size as usize;
                    let cnt = self.pes_buf_cnt as usize;
                    self.pes_buffer[cnt..cnt + n]
                        .copy_from_slice(&self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + n]);
                    self.cur_chunk_pos += n;
                    self.pes_buf_cnt += rec_size as i32;
                    return 0;
                }

                // we have enough; reconstruct this frame with the new hdr
                let n = need as usize;
                let cnt = self.pes_buf_cnt as usize;
                self.pes_buffer[cnt..cnt + n]
                    .copy_from_slice(&self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + n]);
                self.cur_chunk_pos += n;
                // get the PTS out of this PES header (MPEG or AC3)
                let es_offset1 = if self.audio_type == TivoAudio::Mpeg {
                    find_es_header(&TY_MPEG_AUDIO_PACKET, &self.pes_buffer, 5)
                } else {
                    find_es_header(&TY_AC3_AUDIO_PACKET, &self.pes_buffer, 5)
                };
                if es_offset1 < 0 {
                    // Can't find audio PES header in packet.
                } else {
                    let off = es_offset1 as usize + self.pts_offset as usize;
                    self.last_audio_pts = parse_pes_pts(&self.pes_buffer[off..]);
                    // C writes pkt->pts here, but the av_new_packet() below
                    // resets every field: the value never reaches the caller.
                    pkt.pts = self.last_audio_pts;
                }
                self.pes_buf_cnt = 0;
            }
            let size = (rec_size - need) as usize;
            let data = self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + size].to_vec();
            self.cur_chunk_pos += size;
            av_new_packet(pkt, &data);
            pkt.stream_index = 1;

            // S2 DTivo has AC3 packets with 2 padding bytes at end.  This is
            // not allowed in the AC3 spec and will cause problems.  So here
            // we try to trim things.
            // Also, S1 DTivo has alternating short / long AC3 packets.  That
            // is, one packet is short (incomplete) and the next packet has
            // the first one's missing data, plus all of its own.  Strange.
            if self.audio_type == TivoAudio::Ac3 && self.tivo_series == TivoSeries::Series2 {
                if self.ac3_pkt_size + pkt.size() > AC3_PKT_LENGTH {
                    let reduce = pkt.size().min(2);
                    pkt_truncate(pkt, pkt.size() - reduce);
                    self.ac3_pkt_size = 0;
                } else {
                    self.ac3_pkt_size += pkt.size();
                }
            }
        } else if subrec_type == 0x03 {
            let size = rec.rec_size as usize;
            let data = self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + size].to_vec();
            self.cur_chunk_pos += size;
            av_new_packet(pkt, &data);
            pkt.stream_index = 1;
            // MPEG Audio with PES Header, either SA or DTiVo
            // ================================================
            let es_offset1 = find_es_header(&TY_MPEG_AUDIO_PACKET, pkt.data(), 5);

            // SA PES Header, No Audio Data
            // ================================================
            if es_offset1 == 0 && rec_size == 16 {
                self.last_audio_pts = parse_pes_pts(&pkt.data()[SA_PTS_OFFSET as usize..]);
                if self.first_audio_pts == AV_NOPTS_VALUE {
                    self.first_audio_pts = self.last_audio_pts;
                }
                av_new_packet(pkt, &[]); // av_packet_unref(pkt)
                return 0;
            }
            // DTiVo Audio with PES Header
            // ================================================

            // Check for complete PES
            if self.check_sync_pes(pkt, es_offset1, rec.rec_size) == -1 {
                // partial PES header found, nothing else. we're done.
                av_new_packet(pkt, &[]); // av_packet_unref(pkt)
                return 0;
            }
        } else if subrec_type == 0x04 {
            // SA Audio with no PES Header
            // ================================================
            let size = rec.rec_size as usize;
            let data = self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + size].to_vec();
            self.cur_chunk_pos += size;
            av_new_packet(pkt, &data);
            pkt.stream_index = 1;
            pkt.pts = self.last_audio_pts;
        } else if subrec_type == 0x09 {
            let size = rec.rec_size as usize;
            let data = self.chunk[self.cur_chunk_pos..self.cur_chunk_pos + size].to_vec();
            self.cur_chunk_pos += size;
            av_new_packet(pkt, &data);
            pkt.stream_index = 1;

            // DTiVo AC3 Audio Data with PES Header
            // ================================================
            let es_offset1 = find_es_header(&TY_AC3_AUDIO_PACKET, pkt.data(), 5);

            // Check for complete PES
            if self.check_sync_pes(pkt, es_offset1, rec.rec_size) == -1 {
                // partial PES header found, nothing else. we're done.
                av_new_packet(pkt, &[]); // av_packet_unref(pkt)
                return 0;
            }
            // S2 DTivo has invalid long AC3 packets
            if self.tivo_series == TivoSeries::Series2 {
                if pkt.size() > AC3_PKT_LENGTH {
                    pkt_truncate(pkt, pkt.size() - 2);
                    self.ac3_pkt_size = 0;
                } else {
                    self.ac3_pkt_size = pkt.size();
                }
            }
        } else {
            // Unsupported/Unknown
            self.cur_chunk_pos += rec.rec_size as usize;
            return 0;
        }

        1
    }
}

impl InputFormat for TyDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ty"
    }

    fn long_name(&self) -> &'static str {
        "TiVo TY Stream"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.first_audio_pts = AV_NOPTS_VALUE;
        self.last_audio_pts = AV_NOPTS_VALUE;
        self.last_video_pts = AV_NOPTS_VALUE;

        for _ in 0..CHUNK_PEEK_COUNT {
            let _ = avio_read_tracked(&mut self.eof, io, &mut self.chunk);

            let ret = self.analyze_chunk();
            if ret < 0 {
                return Err(ret);
            }
            if self.tivo_series != TivoSeries::Unknown
                && self.audio_type != TivoAudio::Unknown
                && self.tivo_type != TivoType::Unknown
            {
                break;
            }
        }

        if self.tivo_series == TivoSeries::Unknown
            || self.audio_type == TivoAudio::Unknown
            || self.tivo_type == TivoType::Unknown
        {
            return Err(AVERROR_INVALIDDATA);
        }

        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
            // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL_RAW
            set_pts_info(st, 1, 90000);
        }
        {
            let ast = ctx.new_stream();
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

            if self.audio_type == TivoAudio::Mpeg {
                ast.codecpar.codec_id = AV_CODEC_ID_MP2;
                // ffstream(ast)->need_parsing = AVSTREAM_PARSE_FULL_RAW
            } else {
                ast.codecpar.codec_id = AV_CODEC_ID_AC3;
            }
            set_pts_info(ast, 1, 90000);
        }

        self.first_chunk = 1;

        let _ = avio_seek_tracked(&mut self.eof, io, 0, 0);

        ctx.format_name = "ty".to_string();
        ctx.format_long_name = "TiVo TY Stream".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = AVPacket::new(&[]);
        let mut ret: i32 = 0;

        if self.eof {
            return Err(AVERROR_EOF);
        }

        while ret <= 0 {
            if self.rec_hdrs.is_none() || self.first_chunk != 0 || self.cur_rec >= self.num_recs
            {
                if self.get_chunk(io).is_err() || self.num_recs <= 0 {
                    return Err(AVERROR_EOF);
                }
            }

            let rec = match &self.rec_hdrs {
                Some(h) => h[self.cur_rec as usize],
                None => return Err(AVERROR_EOF),
            };
            let rec_size = i64::from(rec.rec_size);
            self.cur_rec += 1;

            if rec_size <= 0 {
                continue;
            }

            if self.cur_chunk_pos as i64 + rec_size > CHUNK_SIZE as i64 {
                return Err(AVERROR_INVALIDDATA);
            }

            if self.eof {
                return Err(AVERROR_EOF);
            }

            match rec.rec_type {
                VIDEO_ID => ret = self.demux_video(&rec, &mut pkt),
                AUDIO_ID => ret = self.demux_audio(&rec, &mut pkt),
                // Invalid record type: ff_dlog + fallthrough
                _ => {
                    // 0x01, 0x02, 0x03 (TiVo data services), 0x05 (unknown)
                    self.cur_chunk_pos += rec.rec_size as usize;
                }
            }
        }

        Ok(pkt)
    }

    fn read_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // ty_read_close: av_freep(&ty->rec_hdrs)
        self.rec_hdrs = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn master_chunk() -> Vec<u8> {
        let mut c = vec![0u8; CHUNK_SIZE];
        c[0..4].copy_from_slice(&TIVO_PES_FILEID.to_be_bytes());
        c[4..8].copy_from_slice(&2u32.to_be_bytes());
        c[8..12].copy_from_slice(&(CHUNK_SIZE as u32).to_be_bytes());
        c
    }

    /// Build a record header + payload.
    fn record(rec_size: u32, subrec: u8, rec_type: u8, ty_pts: u64, payload: &[u8]) -> Vec<u8> {
        let mut h = [0u8; 16];
        h[0] = ((rec_size >> 12) & 0x7f) as u8;
        h[1] = ((rec_size >> 4) & 0xff) as u8;
        h[2] = (((rec_size & 0x0f) << 4) | u32::from(subrec) & 0x0f) as u8;
        h[3] = rec_type;
        h[8..16].copy_from_slice(&ty_pts.to_be_bytes());
        let mut v = h.to_vec();
        v.extend_from_slice(payload);
        v
    }

    /// Assemble a data chunk: 4-byte header, `num_recs` 16-byte record
    /// headers, then the payloads back to back.
    fn data_chunk(records: &[Vec<u8>]) -> Vec<u8> {
        let mut c = vec![0u8; CHUNK_SIZE];
        c[0] = records.len() as u8;
        let mut hdrs = Vec::new();
        for r in records {
            hdrs.extend_from_slice(&r[..16]);
        }
        c[4..4 + hdrs.len()].copy_from_slice(&hdrs);
        let mut pos = 4 + hdrs.len();
        for r in records {
            c[pos..pos + r.len() - 16].copy_from_slice(&r[16..]);
            pos += r.len() - 16;
        }
        c
    }

    /// Standard PES packet: `00 00 01 sid | len | 0x80 0x80 | hdrlen |
    /// PTS(5) | extra_header zeros | payload`.
    fn pes(pts: i64, extra_header: usize, payload: &[u8], stream_id: u8) -> Vec<u8> {
        let mut v = vec![0x00, 0x00, 0x01, stream_id];
        let len = (extra_header + 5 + payload.len()) as u16;
        v.extend_from_slice(&len.to_be_bytes());
        v.push(0x80);
        v.push(0x80);
        v.push((5 + extra_header) as u8);
        let p = pts as u64 & 0x1fff_ffff_ffff;
        v.push(0x21 | ((p >> 29) & 0x0e) as u8);
        v.push(((p >> 22) & 0xff) as u8);
        v.push(((((p >> 15) & 0x7f) << 1) | 1) as u8);
        v.push(((p >> 7) & 0xff) as u8);
        v.push(((p & 0x7f) << 1 | 1) as u8);
        v.resize(v.len() + extra_header, 0);
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn probe_bytes_detects_master_chunk() {
        let mut data = master_chunk();
        assert_eq!(TyDemuxer::probe_bytes(&data), AVPROBE_SCORE_MAX);
        // signature at CHUNK_SIZE offset too
        data.extend_from_slice(&master_chunk());
        assert_eq!(TyDemuxer::probe_bytes(&data), AVPROBE_SCORE_MAX);
        // short buffer
        assert_eq!(TyDemuxer::probe_bytes(&data[..12]), 0);
        // wrong magic
        let mut bad = master_chunk();
        bad[0] = 0;
        assert_eq!(TyDemuxer::probe_bytes(&bad), 0);
        // wrong version
        let mut bad = master_chunk();
        bad[4..8].copy_from_slice(&3u32.to_be_bytes());
        assert_eq!(TyDemuxer::probe_bytes(&bad), 0);
        // wrong chunk size
        let mut bad = master_chunk();
        bad[8..12].copy_from_slice(&0x20001u32.to_be_bytes());
        assert_eq!(TyDemuxer::probe_bytes(&bad), 0);
    }

    #[test]
    fn parse_chunk_headers_normal_and_extended() {
        let mut buf = [0u8; 32];
        // normal record: rec_size 0x12345, subrec 0x3, rec_type 0xc0,
        // ty_pts 0x0102030405060708
        buf[0] = 0x12;
        buf[1] = 0x34;
        buf[2] = 0x53;
        buf[3] = 0xc0;
        buf[8..16].copy_from_slice(&0x0102_0304_0506_0708u64.to_be_bytes());
        // extended record: marker bit set
        buf[16] = 0x80;
        buf[17] = 0x12;
        buf[18] = 0x34;
        buf[19] = 0xe0;
        let h = parse_chunk_headers(&buf, 2);
        assert_eq!(h[0].rec_size, 0x12345);
        assert_eq!(h[0].subrec_type, 0x3);
        assert_eq!(h[0].rec_type, 0xc0);
        assert_eq!(h[0].ty_pts, 0x0102_0304_0506_0708);
        assert_eq!(h[1].rec_size, 0);
        assert_eq!(h[1].ex, [0x01, 0x23]);
        assert_eq!(h[1].rec_type, 0xe0);
        assert_eq!(h[1].ty_pts, 0);
    }

    #[test]
    fn parse_pes_pts_values() {
        // PTS 90000 = 0x15F90
        let mut b = [0u8; 5];
        let p = 90000u64;
        b[0] = 0x21 | ((p >> 29) & 0x0e) as u8;
        b[1] = ((p >> 22) & 0xff) as u8;
        b[2] = ((((p >> 15) & 0x7f) << 1) | 1) as u8;
        b[3] = ((p >> 7) & 0xff) as u8;
        b[4] = (((p & 0x7f) << 1) | 1) as u8;
        assert_eq!(parse_pes_pts(&b), 90000);
        assert_eq!(parse_pes_pts(&[0x00, 0x00, 0x00, 0x00, 0x00]), 0);
    }

    #[test]
    fn find_es_header_scan() {
        let mut buf = [0u8; 16];
        buf[3..7].copy_from_slice(&TY_VIDEO_PACKET);
        assert_eq!(find_es_header(&TY_VIDEO_PACKET, &buf, 5), 3);
        assert_eq!(find_es_header(&TY_MPEG_AUDIO_PACKET, &buf, 5), -1);
        assert_eq!(find_es_header(&TY_VIDEO_PACKET, &buf[..4], 5), -1);
    }

    #[test]
    fn demux_s1_sa_mpeg_end_to_end() {
        // Series 1, Stand-Alone, MPEG audio: subrec 0x6 video markers,
        // subrec 0x0 video with PES, subrec 0x3 SA MPEG audio, subrec 0x4
        // bare audio.
        let video_pes = pes(90000, 2, &[0xaa; 44], 0xe0);
        let audio_pes = pes(180000, 0, &[0xbb; 26], 0xc0);
        let pes_only = pes(270000, 2, &[], 0xc0);
        let records: Vec<Vec<u8>> = vec![
            record(16, 0x6, 0xe0, 0, &[0x01; 16]),
            record(video_pes.len() as u32, 0x0, 0xe0, 0, &video_pes),
            record(audio_pes.len() as u32, 0x3, 0xc0, 0, &audio_pes),
            record(16, 0x3, 0xc0, 0, &pes_only),
            record(20, 0x4, 0xc0, 0, &[0xcc; 20]),
            record(16, 0x6, 0xe0, 0, &[0x01; 16]),
        ];
        let mut data = master_chunk();
        data.extend_from_slice(&data_chunk(&records));

        let mut demux = TyDemuxer::new();
        assert_eq!(demux.probe(&data), AVPROBE_SCORE_MAX);
        let mut ctx = AVFormatContext::new("ty");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_MP2);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 90000));

        let mut sizes = Vec::new();
        let mut pts = Vec::new();
        let mut end = 0;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    sizes.push(p.size());
                    pts.push(p.pts);
                }
                Err(e) => {
                    end = e;
                    break;
                }
            }
        }
        assert_eq!(end, AVERROR_EOF);
        // video 44 bytes (60 - 16), audio 29 bytes (40 - 11), bare 20;
        // the PES-only record updates last_audio_pts to 270000.
        assert_eq!(sizes, vec![44, 29, 20]);
        assert_eq!(pts, vec![90000, 180000, 270000]);
    }
}
