//! Apple CAF (Core Audio Format) demuxer — port of `libavformat/cafdec.c`
//! (`probe`, `read_desc_chunk`, `read_kuki_chunk`, `read_pakt_chunk`,
//! `read_info_chunk`, `read_header`, `read_packet`, `read_seek`).
//!
//! Scope notes:
//! - `desc`/`chan`/`data`/`pakt`/`info`/`free` chunk handling and
//!   packets/seeking are ported verbatim. `kuki` supports AAC `esds`
//!   cookies (via [`crate::esds`], a port of `mov_esds.c`), ALAC old/new
//!   style cookies, FLAC dfLa cookies, Opus synthetic OpusHead, and raw
//!   extradata fallthrough.
//! - `info` entries go to the format-level metadata dictionary
//!   (`AVFormatContext.metadata`), like upstream `s->metadata`.
//! - Variable-size packet tables: the pakt index is stored (pos,
//!   timestamp) per packet; `read_packet` follows the index. The
//!   `mp4_descr_len`-encoded variable packet sizes are ported.
//! - `chan` layouts are parsed like `ff_mov_read_chan`: channel
//!   descriptions (`kCAFChannelLayoutTag_UseChannelDescriptions`), bitmaps,
//!   and layout tags resolved through the complete `mov_ch_layout_map`.
//!   Every resulting layout is retyped canonically.
//!   `AVCodecParameters.ch_layout` only carries a native mask + count, so a
//!   layout that stays custom is kept in [`CafDemuxState::chan_layout`]
//!   (full order + per-channel ids) while `ch_layout` keeps just the
//!   channel count.
//! - `AvioRead` has no seekability flag, so [`CafDemuxer`] carries it
//!   ([`CafDemuxer::set_seekable`], default seekable). For non-seekable
//!   input upstream breaks out of the chunk loop after `data` and does not
//!   skip the data chunk there; both behaviours are modelled.
//! - `strict_std_compliance` is not modelled: excess channel descriptions
//!   are always capped (the default `FF_COMPLIANCE_NORMAL` behaviour).
//! - `need_parsing = AVSTREAM_PARSE_HEADERS` for non-intra codecs is a
//!   parser-layer behaviour; this port has no parser pipeline.

use crate::caf::{btag, caf_codec_get_id, ltag, mov_get_channel_layout, mov_get_lpcm_codec_id};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::intreadwrite::{av_rb16, av_rb32, av_rb64, av_rl32};
use rustmpeg_util::pkt_flag;
use rustmpeg_util::{
    AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL, AV_CHANNEL_ORDER_CUSTOM, AV_NOPTS_VALUE,
    AVChannelCustom, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AVPacket, AVRational, av_dict_set,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `FLAC_STREAMINFO_SIZE`.
const FLAC_STREAMINFO_SIZE: usize = 34;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: i64 = 64;

/// `CafContext` + index bookkeeping.
#[derive(Debug, Default)]
pub struct CafDemuxState {
    pub bytes_per_packet: i32,
    pub frames_per_packet: i32,
    pub num_bytes: i64,
    pub num_packets: i64,
    pub packet_cnt: i64,
    pub frame_cnt: i64,
    pub data_start: i64,
    pub data_size: i64,
    pub remainder: u32,
    /// Packet table entries: (pos, timestamp) for variable packets.
    pub index: Vec<(i64, i64)>,
    /// Full layout decoded from a `chan` chunk's channel descriptions or
    /// layout tag (post `av_channel_layout_retype(CANONICAL)`), including
    /// orders that `AVCodecParameters.ch_layout` cannot hold. Bitmap layouts
    /// are stored in `ch_layout` directly and leave this `None`.
    pub chan_layout: Option<AVChannelLayout>,
}

/// CAF demuxer.
#[derive(Debug)]
pub struct CafDemuxer {
    state: CafDemuxState,
    /// `pb->seekable & AVIO_SEEKABLE_NORMAL` (see [`CafDemuxer::seekable`]).
    seekable: bool,
}

impl Default for CafDemuxer {
    fn default() -> Self {
        Self {
            state: CafDemuxState::default(),
            seekable: true,
        }
    }
}

fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        off += n;
    }
    Ok(())
}

/// `avio_read` into `buf` with C semantics: stops at EOF or on error and
/// leaves the rest of `buf` untouched (callers start from a zeroed buffer,
/// like the `avio_r*` helpers).
fn read_bytes(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let mut off = 0usize;
    while off < buf.len() {
        match io.avio_read(&mut buf[off..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => off += n,
        }
    }
    off
}

/// `avio_r8`: a byte, or 0 at EOF/on error (C semantics).
fn read_u8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    read_bytes(io, &mut b);
    b[0]
}

/// `avio_rb24` (C semantics, see [`read_u8`]).
fn read_rb24(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 3];
    read_bytes(io, &mut b);
    ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32
}

/// `avio_rb32` (C semantics, see [`read_u8`]).
fn read_rb32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_bytes(io, &mut b);
    av_rb32(&b)
}

/// `avio_rl32` (C semantics, see [`read_u8`]).
fn read_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_bytes(io, &mut b);
    av_rl32(&b)
}

/// `avio_rb64` (C semantics, see [`read_u8`]).
fn read_rb64(io: &mut dyn AvioRead) -> u64 {
    let mut b = [0u8; 8];
    read_bytes(io, &mut b);
    av_rb64(&b)
}

fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    if n <= 0 {
        return Ok(());
    }
    let pos = io.avio_tell();
    io.avio_seek(pos.saturating_add(n), 0)?;
    Ok(())
}

/// `ff_mp4_read_descr_len`: variable-length size (MPEG-4 descriptor).
fn mp4_descr_len(io: &mut dyn AvioRead) -> i64 {
    let mut len: i64 = 0;
    for _ in 0..4 {
        let c = read_u8(io);
        len = (len << 7) | i64::from(c & 0x7f);
        if c & 0x80 == 0 {
            break;
        }
    }
    len
}

/// `avio_get_str(pb, INT_MAX, buf, buflen)`: store at most `buflen - 1`
/// bytes, then consume (and discard) the rest of an over-long string up to
/// `maxlen` (INT_MAX for the CAF `info` chunk callers) so that the stream
/// stays aligned for the next entry.
fn read_cstr(io: &mut dyn AvioRead, buflen: usize) -> String {
    let mut out = Vec::new();
    if buflen == 0 {
        return String::new();
    }
    for _ in 0..buflen - 1 {
        let b = read_u8(io);
        if b == 0 {
            return String::from_utf8_lossy(&out).into_owned();
        }
        out.push(b);
    }
    // Buffer full: avio_get_str keeps reading until the terminator.
    while read_u8(io) != 0 {}
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_flac_block_header(buf: &[u8; 4]) -> (bool, u8, u32) {
    let last = buf[0] & 0x80 != 0;
    let ty = buf[0] & 0x7f;
    let size = ((buf[1] as u32) << 16) | ((buf[2] as u32) << 8) | buf[3] as u32;
    (last, ty, size)
}

/// `av_add_index_entry(st, pos, timestamp, 0, 0, AVINDEX_KEYFRAME)` for the
/// CAF packet table. `ff_add_index_entry()` merges an entry whose timestamp
/// already exists (overwriting its position) instead of appending, so equal
/// timestamps (a zero-frame packet) must not grow the index.
fn index_add_entry(index: &mut Vec<(i64, i64)>, pos: i64, timestamp: i64) -> Result<(), i32> {
    if timestamp == AV_NOPTS_VALUE {
        return Err(-22); // AVERROR(EINVAL)
    }
    // ff_index_search_timestamp(entries, n, timestamp, AVSEEK_FLAG_ANY):
    // first entry with timestamp >= wanted, or -1.
    let n = index.len() as i64;
    let mut a: i64 = -1;
    let mut b: i64 = n;
    if n > 0 && index[(n - 1) as usize].1 < timestamp {
        a = n - 1;
    }
    while b - a > 1 {
        let m = (a + b) >> 1;
        let t = index[m as usize].1;
        if t >= timestamp {
            b = m;
        }
        if t <= timestamp {
            a = m;
        }
    }
    if b == n {
        index.push((pos, timestamp));
    } else {
        let old_ts = index[b as usize].1;
        if old_ts != timestamp {
            if old_ts <= timestamp {
                return Err(-1);
            }
            index.insert(b as usize, (pos, timestamp));
        } else {
            // Same timestamp: upstream updates the existing entry in place.
            index[b as usize].0 = pos;
        }
    }
    Ok(())
}

impl CafDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pb->seekable & AVIO_SEEKABLE_NORMAL` for the IO this demuxer will
    /// read (default `true`, like file/memory IO). A non-seekable HTTP or
    /// pipe stream must clear it with [`Self::set_seekable`].
    #[must_use]
    pub fn seekable(&self) -> bool {
        self.seekable
    }

    /// Set the `AVIO_SEEKABLE_NORMAL` equivalent (see [`Self::seekable`]).
    pub fn set_seekable(&mut self, seekable: bool) {
        self.seekable = seekable;
    }

    /// Demuxer state after `read_header` (packet table, decoded `chan`
    /// layout, ...).
    #[must_use]
    pub fn state(&self) -> &CafDemuxState {
        &self.state
    }

    /// `probe`: `caff` + version 1 + `desc` size 32 -> 100.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 20 {
            return 0;
        }
        if &data[0..4] != b"caff" {
            return 0;
        }
        if av_rb16(&data[4..6]) != 1 {
            return 0;
        }
        if &data[8..12] != b"desc" {
            return 0;
        }
        if av_rb64(&data[12..20]) != 32 {
            return 0;
        }
        AVPROBE_SCORE_MAX
    }

    fn read_desc_chunk(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        ctx.new_stream();
        let st_idx = ctx.streams.len() - 1;
        let sample_rate_f = f64::from_bits(read_rb64(io));
        // av_clipd(a, 0, INT_MAX) = FFMIN(FFMAX(a, 0), INT_MAX): NaN -> 0.
        let sample_rate = if sample_rate_f.is_nan() || sample_rate_f < 0.0 {
            0
        } else if sample_rate_f > i32::MAX as f64 {
            i32::MAX
        } else {
            sample_rate_f as i32
        };
        let codec_tag = read_rl32(io);
        let flags = read_rb32(io);
        let bytes_per_packet = read_rb32(io) as i32;
        let frames_per_packet = read_rb32(io) as i32;
        let channels = read_rb32(io) as i32;
        let bits = read_rb32(io) as i32;

        self.state.bytes_per_packet = bytes_per_packet;
        self.state.frames_per_packet = frames_per_packet;

        let st = &mut ctx.streams[st_idx];
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.codec_tag = codec_tag;
        st.codecpar.block_align = bytes_per_packet;
        st.codecpar.frame_size = if frames_per_packet != 1 {
            frames_per_packet
        } else {
            0
        };
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.bits_per_coded_sample = bits;
        if bytes_per_packet < 0 || frames_per_packet < 0 || channels < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // C computes this in uint64_t then assigns to int64_t (wrapping).
        st.codecpar.bit_rate = if frames_per_packet > 0 && bytes_per_packet > 0 {
            ((sample_rate as u32 as u64)
                .wrapping_mul(bytes_per_packet as u32 as u64)
                .wrapping_mul(8)
                / (frames_per_packet as u32 as u64)) as i64
        } else {
            0
        };

        st.codecpar.codec_id = if codec_tag == ltag(b'l', b'p', b'c', b'm') {
            mov_get_lpcm_codec_id(bits, ((flags as i32) ^ 0x2) | 0x4)
        } else {
            caf_codec_get_id(codec_tag)
        };
        Ok(())
    }

    /// `read_kuki_chunk`.
    fn read_kuki_chunk(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        size: i64,
    ) -> Result<(), i32> {
        if size < 0 || size > i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_id = ctx.streams[0].codecpar.codec_id;
        if codec_id == AV_CODEC_ID_AAC {
            // The magic cookie format for AAC is an mp4 esds atom. The lavc
            // AAC decoder requires the data from the codec specific
            // description as extradata input.
            let strt = io.avio_tell();
            crate::esds::ff_mov_read_esds(io, &mut ctx.streams[0].codecpar);
            let skip_len = size - (io.avio_tell() - strt);
            if skip_len < 0
                || ctx.streams[0].codecpar.extradata.is_empty()
                || ctx.streams[0].codecpar.codec_id != AV_CODEC_ID_AAC
            {
                return Err(AVERROR_INVALIDDATA);
            }
            skip(io, skip_len)?;
        } else if codec_id == AV_CODEC_ID_ALAC {
            const ALAC_PREAMBLE: usize = 12;
            const ALAC_HEADER: usize = 36;
            const ALAC_NEW_KUKI: usize = 24;
            if size < ALAC_NEW_KUKI as i64 {
                skip(io, size)?;
                return Err(AVERROR_INVALIDDATA);
            }
            let mut preamble = [0u8; ALAC_PREAMBLE];
            read_exact(io, &mut preamble)?;
            let mut extra = vec![0u8; ALAC_HEADER];
            if &preamble[4..12] == b"frmaalac" {
                if size < (ALAC_PREAMBLE + ALAC_HEADER) as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                read_exact(io, &mut extra)?;
                skip(io, size - (ALAC_PREAMBLE + ALAC_HEADER) as i64)?;
            } else {
                extra[0..4].copy_from_slice(&36u32.to_be_bytes());
                extra[4..8].copy_from_slice(b"alac");
                extra[8..12].copy_from_slice(&0u32.to_be_bytes());
                extra[12..24].copy_from_slice(&preamble);
                read_exact(io, &mut extra[24..36])?;
                skip(io, size - ALAC_NEW_KUKI as i64)?;
            }
            ctx.streams[0].codecpar.extradata = extra;
        } else if codec_id == AV_CODEC_ID_FLAC {
            if size < (16 + FLAC_STREAMINFO_SIZE) as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            if read_u8(io) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _flags = read_rb24(io);
            let mut buf4 = [0u8; 4];
            read_exact(io, &mut buf4)?;
            if &buf4 != b"dfLa" {
                return Err(AVERROR_INVALIDDATA);
            }
            if read_u8(io) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _flags = read_rb24(io);
            let mut block_hdr = [0u8; 4];
            read_exact(io, &mut block_hdr)?;
            let (_last, ty, sz) = parse_flac_block_header(&block_hdr);
            if ty != 0 || sz as usize != FLAC_STREAMINFO_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut extra = vec![0u8; FLAC_STREAMINFO_SIZE];
            read_exact(io, &mut extra)?;
            ctx.streams[0].codecpar.extradata = extra;
            // Upstream stops reading the cookie here (warning about ignored
            // non-STREAMINFO blocks when !last); the caller's chunk skip
            // consumes the rest. Do it here so the position matches on both
            // seekable and non-seekable IO.
            let consumed = 4 + 4 + 4 + 4 + FLAC_STREAMINFO_SIZE as i64;
            skip(io, size - consumed)?;
        } else if codec_id == AV_CODEC_ID_OPUS {
            if ctx.streams[0].codecpar.ch_layout.nb_channels > 2 {
                return Err(AVERROR_PATCHWELCOME);
            }
            let mut extra = [0u8; 19];
            extra[0..4].copy_from_slice(&btag(b'O', b'p', b'u', b's').to_be_bytes());
            extra[4..8].copy_from_slice(&btag(b'H', b'e', b'a', b'd').to_be_bytes());
            extra[8] = 1;
            extra[9] = ctx.streams[0].codecpar.ch_layout.nb_channels as u8;
            extra[10..12]
                .copy_from_slice(&(ctx.streams[0].codecpar.initial_padding as u16).to_le_bytes());
            extra[12..16]
                .copy_from_slice(&(ctx.streams[0].codecpar.sample_rate as u32).to_le_bytes());
            extra[16..18].copy_from_slice(&0u16.to_le_bytes());
            extra[18] = 0;
            ctx.streams[0].codecpar.extradata = extra.to_vec();
            skip(io, size)?;
        } else {
            let n = size as usize;
            let mut extra = vec![0u8; n];
            read_exact(io, &mut extra)?;
            ctx.streams[0].codecpar.extradata = extra;
        }
        Ok(())
    }

    /// `read_pakt_chunk`.
    fn read_pakt_chunk(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        size: i64,
    ) -> Result<(), i32> {
        let ccount = io.avio_tell();
        let mut num_packets = read_rb64(io) as i64;
        if num_packets < 0 || num_packets > i64::from(i32::MAX) / 24 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_frames_raw = read_rb64(io) as i64;
        let priming = read_rb32(io);
        let remainder = read_rb32(io);
        if priming > i32::MAX as u32
            || remainder > i32::MAX as u32
            || nb_frames_raw < 0
            || i64::MAX - i64::from(priming) - i64::from(remainder) < nb_frames_raw
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.state.remainder = remainder;
        self.state.frame_cnt = -i64::from(priming);
        ctx.streams[0].codecpar.initial_padding = priming as i32;
        ctx.streams[0].nb_frames = nb_frames_raw + i64::from(priming) + i64::from(remainder);
        if ctx.streams[0].codecpar.codec_id == AV_CODEC_ID_OPUS
            && !ctx.streams[0].codecpar.extradata.is_empty()
            && ctx.streams[0].codecpar.extradata.len() >= 12
        {
            let p = ctx.streams[0].codecpar.initial_padding as u16;
            ctx.streams[0].codecpar.extradata[10..12].copy_from_slice(&p.to_le_bytes());
        }

        let mut pos: i64 = 0;
        let mut nb_frames = self.state.frames_per_packet;
        if self.state.bytes_per_packet > 0 && self.state.frames_per_packet > 0 {
            if num_packets == 0 {
                if self.state.data_size < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.state.data_size > 0 {
                    num_packets = self.state.data_size / i64::from(self.state.bytes_per_packet);
                } else {
                    let fpp = i64::from(self.state.frames_per_packet);
                    let nbf = ctx.streams[0].nb_frames;
                    num_packets = nbf / fpp + i64::from(nbf % fpp != 0);
                }
                let lim = self
                    .state
                    .bytes_per_packet
                    .max(self.state.frames_per_packet) as i64;
                if lim > 0 && num_packets > i64::MAX / lim {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            let frames = i64::from(self.state.frames_per_packet).saturating_mul(num_packets);
            ctx.streams[0].duration = frames - i64::from(priming);
            pos = i64::from(self.state.bytes_per_packet).saturating_mul(num_packets);
        } else {
            ctx.streams[0].duration = self.state.frame_cnt;
            self.state.index.clear();
            for _ in 0..num_packets {
                if io.avio_eof() {
                    return Err(AVERROR_INVALIDDATA);
                }
                index_add_entry(&mut self.state.index, pos, ctx.streams[0].duration)?;
                if self.state.bytes_per_packet > 0 {
                    pos += i64::from(self.state.bytes_per_packet);
                } else {
                    pos += mp4_descr_len(io);
                }
                if self.state.frames_per_packet > 0 {
                    nb_frames = self.state.frames_per_packet;
                } else {
                    nb_frames = mp4_descr_len(io) as i32;
                }
                ctx.streams[0].duration += i64::from(nb_frames);
            }
        }
        if ctx.streams[0].duration < i64::from(remainder) {
            return Err(AVERROR_INVALIDDATA);
        }
        if i64::from(self.state.remainder) > i64::from(nb_frames) {
            self.state.remainder = 0;
        }
        ctx.streams[0].duration -= i64::from(self.state.remainder);
        if io.avio_tell() - ccount > size || size > i64::MAX - ccount {
            return Err(AVERROR_INVALIDDATA);
        }
        io.avio_seek(ccount + size, 0)?;
        self.state.num_packets = num_packets;
        self.state.num_bytes = pos;
        Ok(())
    }

    fn read_info_chunk(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, size: i64) {
        let nb_entries = read_rb32(io);
        if 3 * u64::from(nb_entries) > size.max(0) as u64 {
            return;
        }
        for _ in 0..nb_entries {
            if io.avio_eof() {
                break;
            }
            let key = read_cstr(io, 32);
            let value = read_cstr(io, 1024);
            if key.is_empty() {
                continue;
            }
            // av_dict_set(&s->metadata, key, value, 0)
            let _ = av_dict_set(
                &mut ctx.metadata,
                Some(key.as_str()),
                Some(value.as_str()),
                0,
            );
        }
    }

    /// `ff_mov_read_chan()` (mov_chan.c). `strict_std_compliance` is not
    /// modelled: the default normal-compliance behaviour (cap excess
    /// descriptions) is used.
    fn read_chan(
        &mut self,
        par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
        io: &mut dyn AvioRead,
        size: i64,
    ) -> Result<(), i32> {
        if size < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut size = size;
        let layout_tag = read_rb32(io);
        let bitmap = read_rb32(io);
        let mut num_descr = read_rb32(io);
        if u64::from(num_descr) * 20 > (size - 12) as u64 {
            // Upstream returns 0; the caller seeks over the chunk.
            return Ok(());
        }
        let mut ret = 0;
        if layout_tag == 0 {
            // MOV_CH_LAYOUT_USE_DESCRIPTIONS: kCAFChannelLayoutTag_UseChannelDescriptions.
            let mut tmp = AVChannelLayout {
                order: AV_CHANNEL_ORDER_CUSTOM,
                ..AVChannelLayout::default()
            };
            let nb_channels = par.ch_layout.nb_channels;
            if num_descr == 0 || i64::from(num_descr) < i64::from(nb_channels) {
                return Err(AVERROR_INVALIDDATA);
            }
            if i64::from(num_descr) > i64::from(nb_channels) {
                // strict_std_compliance defaults to FF_COMPLIANCE_NORMAL:
                // warn and cap instead of failing.
                num_descr = nb_channels as u32;
            }
            if nb_channels <= 0 {
                ret = -22; // AVERROR(EINVAL)
            } else {
                for _ in 0..num_descr {
                    if io.avio_eof() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let label = read_rb32(io); // mChannelLabel
                    let _flags = read_rb32(io); // mChannelFlags
                    let _c0 = read_rl32(io); // mCoordinates[0]
                    let _c1 = read_rl32(io); // mCoordinates[1]
                    let _c2 = read_rl32(io); // mCoordinates[2]
                    size -= 20;
                    tmp.map.push(AVChannelCustom {
                        id: crate::caf::mov_get_channel_id(label),
                        name: String::new(),
                    });
                    tmp.nb_channels += 1;
                }
                ret = tmp.retype(0, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL);
                if ret >= 0 {
                    // The codecpar view can only carry a mask + count; the
                    // full layout (order, per-channel ids) is kept in state.
                    par.ch_layout = ChannelLayout {
                        mask: tmp.mask,
                        nb_channels: tmp.nb_channels,
                    };
                    self.state.chan_layout = Some(tmp);
                    ret = 0;
                }
            }
        } else if layout_tag == 0x10000 {
            // MOV_CH_LAYOUT_USE_BITMAP: kCAFChannelLayoutTag_UseChannelBitmap.
            let pop = bitmap.count_ones() as i32;
            if (par.ch_layout.nb_channels == 0 || pop == par.ch_layout.nb_channels)
                && bitmap < 0x40000
            {
                par.ch_layout = ChannelLayout::from_mask(u64::from(bitmap));
                // The native bitmap replaces any previously decoded layout.
                self.state.chan_layout = None;
            }
        } else if layout_tag & 0xFFFF != 0 {
            let nb = (layout_tag & 0xFFFF) as i32;
            if par.ch_layout.nb_channels == 0 {
                par.ch_layout.nb_channels = nb;
            }
            if nb == par.ch_layout.nb_channels {
                match mov_get_channel_layout(layout_tag, par.ch_layout.nb_channels) {
                    Ok(Some(l)) => {
                        // The codecpar view can only carry a mask + count;
                        // the full layout (order, per-channel ids) is kept
                        // in state.
                        par.ch_layout = ChannelLayout {
                            mask: l.mask,
                            nb_channels: l.nb_channels,
                        };
                        self.state.chan_layout = Some(l);
                    }
                    Ok(None) => {} // unknown tag: upstream leaves it untouched
                    Err(e) => return Err(e),
                }
            }
        }
        skip(io, size - 12)?;
        if ret < 0 { Err(ret) } else { Ok(()) }
    }
}

impl InputFormat for CafDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "caf"
    }

    fn long_name(&self) -> &'static str {
        "Apple CAF (Core Audio Format)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        skip(io, 8)?; // magic, version, file flags
        let mut magic = [0u8; 4];
        read_exact(io, &mut magic)?;
        if &magic != b"desc" {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = read_rb64(io);
        if size != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.read_desc_chunk(ctx, io)?;

        let mut found_data = false;
        self.state.data_size = -1;
        self.state.data_start = 0;
        while !io.avio_eof() {
            // Stop at the data chunk if seeking is not supported or the
            // data chunk size is unknown.
            if found_data && (self.state.data_size < 0 || !self.seekable) {
                break;
            }
            let mut tagb = [0u8; 4];
            let n = io.avio_read(&mut tagb)?;
            if n < 4 {
                break;
            }
            let sz = read_rb64(io) as i64;
            let pos = io.avio_tell();
            if io.avio_eof() && n < 4 {
                break;
            }
            let tag = av_rb32(&tagb);
            let tag_data = btag(b'd', b'a', b't', b'a');
            if tag == tag_data {
                if sz < 4 && sz != -1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                skip(io, 4)?; // edit count
                self.state.data_start = io.avio_tell();
                self.state.data_size = if sz < 0 { -1 } else { sz - 4 };
                if self.state.data_start < 0
                    || self.state.data_size > i64::MAX - self.state.data_start
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.state.data_size > 0 && self.seekable {
                    skip(io, self.state.data_size)?;
                }
                found_data = true;
            } else if tag == btag(b'c', b'h', b'a', b'n') {
                self.read_chan(&mut ctx.streams[0].codecpar, io, sz)?;
            } else if tag == btag(b'k', b'u', b'k', b'i') {
                // Upstream maps any read_kuki_chunk() failure to INVALIDDATA.
                self.read_kuki_chunk(ctx, io, sz)
                    .map_err(|_| AVERROR_INVALIDDATA)?;
            } else if tag == btag(b'p', b'a', b'k', b't') {
                // Upstream maps any read_pakt_chunk() failure to INVALIDDATA.
                self.read_pakt_chunk(ctx, io, sz)
                    .map_err(|_| AVERROR_INVALIDDATA)?;
            } else if tag == btag(b'i', b'n', b'f', b'o') {
                self.read_info_chunk(ctx, io, sz);
            } else {
                // 'free' and unknown chunks: upstream's default case falls
                // through to the 'free' case.
                if sz < 0 && found_data {
                    break;
                }
                if sz < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            // Skip the rest of the chunk, without skipping data on pipes.
            if sz > 0 && (tag != tag_data || self.seekable) {
                if pos > i64::MAX - sz {
                    return Err(AVERROR_INVALIDDATA);
                }
                io.avio_seek(pos + sz, 0)?;
            }
        }

        if !found_data {
            return Err(AVERROR_INVALIDDATA);
        }

        // found_data:
        if self.state.bytes_per_packet > 0 && self.state.frames_per_packet > 0 {
            if self.state.data_size > 0
                && self.state.data_size / i64::from(self.state.bytes_per_packet)
                    < i64::MAX / i64::from(self.state.frames_per_packet)
            {
                ctx.streams[0].nb_frames = (self.state.data_size
                    / i64::from(self.state.bytes_per_packet))
                    * i64::from(self.state.frames_per_packet);
            }
        } else if !self.state.index.is_empty() && ctx.streams[0].duration > 0 {
            let sr = ctx.streams[0].codecpar.sample_rate;
            let ratio = self.state.data_size / ctx.streams[0].duration;
            if sr != 0 && ratio > i64::MAX / i64::from(sr) / 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[0].codecpar.bit_rate = i64::from(sr) * 8 * ratio;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }

        let sr = ctx.streams[0].codecpar.sample_rate;
        // avpriv_set_pts_info(st, 64, 1, sample_rate) ignores an invalid
        // timebase (0 denominator) and leaves the default 0/1 in place.
        if sr > 0 {
            ctx.streams[0].time_base = AVRational::new(1, sr);
        }
        ctx.streams[0].start_time = 0;
        if self.state.data_size >= 0 {
            io.avio_seek(self.state.data_start, 0)?;
        }
        ctx.format_name = "caf".to_string();
        ctx.format_long_name = "Apple CAF (Core Audio Format)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let mut left: i64 = 4096;
        if self.state.data_size >= 0 {
            left = (self.state.data_start + self.state.data_size) - io.avio_tell();
            if left == 0 {
                return Err(AVERROR_EOF);
            }
            if left < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut pkt_size: i64 = i64::from(self.state.bytes_per_packet);
        let mut pkt_frames: i64 = i64::from(self.state.frames_per_packet);
        let mut priming: u32 = 0;
        let mut remainder: u32 = 0;

        if pkt_size > 0 && pkt_frames == 1 {
            pkt_size = (4096 / pkt_size) * pkt_size;
            pkt_size = pkt_size.min(left);
            pkt_frames = pkt_size / i64::from(self.state.bytes_per_packet);
        } else if !self.state.index.is_empty() {
            let n = self.state.index.len() as i64;
            if self.state.packet_cnt < n - 1 {
                let i = self.state.packet_cnt as usize;
                pkt_size = self.state.index[i + 1].0 - self.state.index[i].0;
                pkt_frames = self.state.index[i + 1].1 - self.state.index[i].1;
            } else if self.state.packet_cnt == n - 1 {
                let i = self.state.packet_cnt as usize;
                pkt_size = self.state.num_bytes - self.state.index[i].0;
                pkt_frames = ctx.streams[0].duration - self.state.index[i].1;
                remainder = self.state.remainder;
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if self.state.packet_cnt + 1 == self.state.num_packets {
            pkt_frames -= i64::from(self.state.remainder);
            remainder = self.state.remainder;
        }

        if pkt_size <= 0 || pkt_frames <= 0 || pkt_size > left {
            return Err(AVERROR_INVALIDDATA);
        }
        // av_get_packet(): fill the requested size; a short read shrinks the
        // packet and marks it corrupt (append_packet_chunked()).
        let requested = pkt_size as usize;
        let mut buf = vec![0u8; requested];
        let mut off = 0usize;
        while off < requested {
            match io.avio_read(&mut buf[off..]) {
                Ok(0) => break,
                Ok(n) => off += n,
                Err(e) => return Err(e),
            }
        }
        if off == 0 {
            return Err(AVERROR_EOF);
        }
        buf.truncate(off);
        let short = off < requested;
        if self.state.packet_cnt == 0 {
            priming = ctx.streams[0].codecpar.initial_padding as u32;
        }
        let mut pkt = AVPacket::new(&buf);
        if short {
            pkt.flags |= pkt_flag::CORRUPT; // AV_PKT_FLAG_CORRUPT
        }
        if priming > 0 || remainder > 0 {
            let mut sd = vec![0u8; 10];
            sd[0..4].copy_from_slice(&priming.to_le_bytes());
            sd[4..8].copy_from_slice(&remainder.to_le_bytes());
            pkt.side_data.push((12, sd)); // AV_PKT_DATA_SKIP_SAMPLES = 12
        }
        pkt.duration = pkt_frames;
        pkt.stream_index = 0;
        pkt.pts = self.state.frame_cnt;
        pkt.dts = self.state.frame_cnt;
        pkt.pos = io.avio_tell() - off as i64;
        pkt.time_base = ctx.streams[0].time_base;
        self.state.packet_cnt += 1;
        self.state.frame_cnt += pkt_frames;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let timestamp = ts.max(0);
        let (mut packet_cnt, mut frame_cnt, pos): (i64, i64, i64);
        if self.state.frames_per_packet > 0 && self.state.bytes_per_packet > 0 {
            let limit = if self.state.data_size >= 0 {
                self.state.data_size
            } else {
                i64::MAX
            };
            packet_cnt = timestamp / i64::from(self.state.frames_per_packet);
            let bpp = i64::from(self.state.bytes_per_packet);
            if bpp <= 0 {
                return Err(-1);
            }
            if packet_cnt > limit / bpp {
                if self.state.data_size < 0 {
                    return Err(-1);
                }
                pos = limit;
            } else {
                pos = packet_cnt * bpp;
            }
            packet_cnt = pos / bpp;
            frame_cnt = i64::from(self.state.frames_per_packet) * packet_cnt
                - i64::from(ctx.streams[0].codecpar.initial_padding);
        } else if !self.state.index.is_empty() {
            // av_index_search_timestamp (backward by default, keyframe-only;
            // every CAF index entry is a keyframe).
            let mut idx: Option<usize> = None;
            for (i, &(_, t)) in self.state.index.iter().enumerate() {
                if t <= timestamp {
                    idx = Some(i);
                }
            }
            let idx = match idx {
                Some(i) => i,
                None => return Err(-1),
            };
            packet_cnt = idx as i64;
            frame_cnt = self.state.index[idx].1;
            pos = self.state.index[idx].0;
        } else {
            return Err(-1);
        }
        if pos > i64::MAX - self.state.data_start {
            return Err(-1);
        }
        io.avio_seek(pos + self.state.data_start, 0)
            .map_err(|_| -1)?;
        self.state.packet_cnt = packet_cnt;
        self.state.frame_cnt = frame_cnt;
        let _ = &mut frame_cnt;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn build_caf_pcm(samples: &[i16]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"caff");
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&0u16.to_be_bytes());
        v.extend_from_slice(b"desc");
        v.extend_from_slice(&32u64.to_be_bytes());
        v.extend_from_slice(&(8000u32 as f64).to_bits().to_be_bytes());
        v.extend_from_slice(b"lpcm");
        v.extend_from_slice(&0u32.to_be_bytes()); // flags: BE signed
        v.extend_from_slice(&2u32.to_be_bytes()); // bytes per packet
        v.extend_from_slice(&1u32.to_be_bytes()); // frames per packet
        v.extend_from_slice(&1u32.to_be_bytes()); // channels
        v.extend_from_slice(&16u32.to_be_bytes());
        v.extend_from_slice(b"chan");
        v.extend_from_slice(&12u64.to_be_bytes());
        v.extend_from_slice(&crate::caf::chan_payload(crate::caf::layout_masks::MONO));
        v.extend_from_slice(b"data");
        let chunk_size = (samples.len() * 2 + 4) as u64;
        v.extend_from_slice(&chunk_size.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        for s in samples {
            v.extend_from_slice(&s.to_be_bytes());
        }
        v
    }

    #[test]
    fn probe_scores() {
        let f = build_caf_pcm(&[1, 2, 3, 4]);
        assert_eq!(CafDemuxer::probe_bytes(&f), 100);
        assert_eq!(
            CafDemuxer::probe_bytes(b"caff\0\0\0\0desc\0\0\0\0\0\0\0\x20"),
            0
        );
        assert_eq!(CafDemuxer::probe_bytes(b"notcaf"), 0);
    }

    #[test]
    fn header_packets_seek() {
        let f = build_caf_pcm(&[1, -2, 3, -4]);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("t.caf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S16BE);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.ch_layout.mask, crate::caf::layout_masks::MONO);
        assert_eq!(st.codecpar.block_align, 2);
        assert_eq!(st.codecpar.bit_rate, 128000);
        assert_eq!(st.nb_frames, 4);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[0, 1, 0xff, 0xfe, 0, 3, 0xff, 0xfc]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 4);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        // seek to frame 2
        d.read_seek(&mut ctx, &mut io, 2, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 2);
        assert_eq!(p.data(), &[0, 3, 0xff, 0xfc]);
    }

    #[test]
    fn variable_packet_table() {
        // pakt with 2 entries of variable descriptors: [2 bytes/4 frames], [4 bytes/6 frames]
        let mut v = Vec::new();
        v.extend_from_slice(b"caff");
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&0u16.to_be_bytes());
        v.extend_from_slice(b"desc");
        v.extend_from_slice(&32u64.to_be_bytes());
        v.extend_from_slice(&(8000u32 as f64).to_bits().to_be_bytes());
        v.extend_from_slice(b"a\x00s\x00"); // bogus codec tag
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes()); // bytes/packet variable
        v.extend_from_slice(&0u32.to_be_bytes()); // frames/packet variable
        v.extend_from_slice(&1u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(b"pakt");
        let mut pakt = Vec::new();
        pakt.extend_from_slice(&2u64.to_be_bytes()); // num packets
        pakt.extend_from_slice(&10u64.to_be_bytes()); // nb frames
        pakt.extend_from_slice(&0u32.to_be_bytes()); // priming
        pakt.extend_from_slice(&0u32.to_be_bytes()); // remainder
        pakt.push(0x02);
        pakt.push(0x04);
        pakt.push(0x04);
        pakt.push(0x06);
        v.extend_from_slice(&(pakt.len() as u64).to_be_bytes());
        v.extend_from_slice(&pakt);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(4u64 + 6).to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("v.caf");
        let mut io = MemoryIo::from_slice(&v);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].duration, 10);
        // sample_rate*8*(data_size/duration) = 8000*8*(6/10) = 38400
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 8000 * 8 * (6 / 10));
        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.data().len(), 2);
        assert_eq!(p1.duration, 4);
        let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.data().len(), 4);
        assert_eq!(p2.duration, 6);
        assert_eq!(p2.pts, 4);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn info_chunk_metadata() {
        let mut v = build_caf_pcm(&[1, 2]);
        // Insert info before data? Simplest: rebuild with info chunk.
        v.clear();
        v.extend_from_slice(b"caff");
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&0u16.to_be_bytes());
        v.extend_from_slice(b"desc");
        v.extend_from_slice(&32u64.to_be_bytes());
        v.extend_from_slice(&(8000u32 as f64).to_bits().to_be_bytes());
        v.extend_from_slice(b"lpcm");
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&2u32.to_be_bytes());
        v.extend_from_slice(&1u32.to_be_bytes());
        v.extend_from_slice(&1u32.to_be_bytes());
        v.extend_from_slice(&16u32.to_be_bytes());
        let info = b"\0\0\0\x01title\0hello\0";
        v.extend_from_slice(b"info");
        v.extend_from_slice(&(info.len() as u64).to_be_bytes());
        v.extend_from_slice(info);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(4u64 + 4).to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&[0, 1, 0, 2]);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("i.caf");
        let mut io = MemoryIo::from_slice(&v);
        d.read_header(&mut ctx, &mut io).unwrap();
        let md = ctx.metadata.as_ref().unwrap();
        assert_eq!(md.entries().len(), 1);
        assert_eq!(md.entries()[0].key, "title");
        assert_eq!(md.entries()[0].value.as_deref(), Some("hello"));
        assert!(ctx.streams[0].metadata.is_empty());
    }

    /// CAF with an AAC `desc` and the given `kuki` cookie payload.
    fn build_caf_aac_kuki(kuki: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"caff");
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&0u16.to_be_bytes());
        v.extend_from_slice(b"desc");
        v.extend_from_slice(&32u64.to_be_bytes());
        v.extend_from_slice(&(8000u32 as f64).to_bits().to_be_bytes());
        v.extend_from_slice(b"aac ");
        v.extend_from_slice(&0u32.to_be_bytes()); // flags
        v.extend_from_slice(&2u32.to_be_bytes()); // bytes per packet
        v.extend_from_slice(&1u32.to_be_bytes()); // frames per packet
        v.extend_from_slice(&2u32.to_be_bytes()); // channels
        v.extend_from_slice(&0u32.to_be_bytes()); // bits
        v.extend_from_slice(b"kuki");
        v.extend_from_slice(&(kuki.len() as u64).to_be_bytes());
        v.extend_from_slice(kuki);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&8u64.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&[0, 0, 0, 0]);
        v
    }

    /// `esds` cookie with the given object type and a 2-byte
    /// AudioSpecificConfig (AAC-LC 44.1 kHz stereo).
    fn esds_cookie(object_type: u8) -> Vec<u8> {
        let mut v = vec![0u8; 4];
        v.extend_from_slice(&[3, 0x03, 0x00, 0x01, 0x00]);
        v.extend_from_slice(&[4, 0x0d]);
        v.extend_from_slice(&[object_type, 0x15, 0, 0, 0, 0, 1, 0x77, 0, 0, 0, 0xbb, 0xe0]);
        v.extend_from_slice(&[5, 0x02, 0x12, 0x10]);
        v
    }

    #[test]
    fn aac_esds_kuki_updates_parameters() {
        let f = build_caf_aac_kuki(&esds_cookie(0x40));
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("a.caf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let par = &ctx.streams[0].codecpar;
        assert_eq!(par.codec_id, AV_CODEC_ID_AAC);
        assert_eq!(par.extradata, vec![0x12, 0x10]);
        assert_eq!(par.sample_rate, 44100);
        assert_eq!(par.ch_layout.nb_channels, 2);
        assert_eq!(par.ch_layout.mask, 0);
        assert_eq!(par.frame_size, 1024);
    }

    #[test]
    fn aac_kuki_with_non_aac_object_type_is_rejected() {
        // 0x69 maps to MP3 and deliberately leaves the specific config
        // unread, so the CAF AAC cookie check fails.
        let f = build_caf_aac_kuki(&esds_cookie(0x69));
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("a.caf");
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn aac_kuki_without_specific_config_is_rejected() {
        let mut cookie = vec![0u8; 4];
        cookie.extend_from_slice(&[3, 0x03, 0x00, 0x01, 0x00]);
        cookie.extend_from_slice(&[4, 0x0d]);
        cookie.extend_from_slice(&[0x40, 0x15, 0, 0, 0, 0, 1, 0x77, 0, 0, 0xbb, 0xe0]);
        cookie.extend_from_slice(&[6, 0x01, 0x02]); // SL descriptor, no DecSpecific
        let f = build_caf_aac_kuki(&cookie);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("a.caf");
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn info_overlong_key_still_consumes_terminator() {
        // avio_get_str() stores buflen-1 bytes but keeps reading until the
        // NUL, so the following value/entry stay aligned.
        let long_key = "k".repeat(40);
        let mut info = Vec::new();
        info.extend_from_slice(&2u32.to_be_bytes());
        info.extend_from_slice(long_key.as_bytes());
        info.extend_from_slice(b"\0v\0title\0hello\0");
        let size = info.len() as i64;
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("i.caf");
        ctx.new_stream();
        let mut io = MemoryIo::from_slice(&info);
        d.read_info_chunk(&mut ctx, &mut io, size);
        let md = ctx.metadata.as_ref().unwrap();
        assert_eq!(md.entries().len(), 2);
        assert_eq!(md.entries()[0].key, "k".repeat(31));
        assert_eq!(md.entries()[0].value.as_deref(), Some("v"));
        assert_eq!(md.entries()[1].key, "title");
        assert_eq!(md.entries()[1].value.as_deref(), Some("hello"));
    }

    #[test]
    fn alac_new_style_cookie_is_fabricated() {
        // ALAC_PREAMBLE(12) + ALAC_NEW_KUKI-12: the 36-byte old-style header
        // is rebuilt as size/'alac'/0/preamble/next 12 bytes.
        let preamble: [u8; 12] = [0, 0, 0, 12, b'a', b'l', b'a', b'c', 0x11, 0x22, 0x33, 0x44];
        let tail: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut kuki = Vec::new();
        kuki.extend_from_slice(&preamble);
        kuki.extend_from_slice(&tail);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("a.caf");
        ctx.new_stream();
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_ALAC;
        ctx.streams[0].codecpar.ch_layout.nb_channels = 1;
        let mut io = MemoryIo::from_slice(&kuki);
        d.read_kuki_chunk(&mut ctx, &mut io, kuki.len() as i64)
            .unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&36u32.to_be_bytes());
        expected.extend_from_slice(b"alac");
        expected.extend_from_slice(&0u32.to_be_bytes());
        expected.extend_from_slice(&preamble);
        expected.extend_from_slice(&tail);
        assert_eq!(ctx.streams[0].codecpar.extradata, expected);
        assert_eq!(io.avio_tell(), 24);
    }

    /// CAF with a raw `desc` chunk, extra chunks and a `data` chunk.
    fn build_caf_desc(
        sample_rate: f64,
        codec_tag: &[u8; 4],
        flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        channels: u32,
        bits: u32,
        extra: &[(&[u8; 4], &[u8])],
        payload: &[u8],
    ) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"caff");
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&0u16.to_be_bytes());
        v.extend_from_slice(b"desc");
        v.extend_from_slice(&32u64.to_be_bytes());
        v.extend_from_slice(&sample_rate.to_bits().to_be_bytes());
        v.extend_from_slice(codec_tag);
        v.extend_from_slice(&flags.to_be_bytes());
        v.extend_from_slice(&bytes_per_packet.to_be_bytes());
        v.extend_from_slice(&frames_per_packet.to_be_bytes());
        v.extend_from_slice(&channels.to_be_bytes());
        v.extend_from_slice(&bits.to_be_bytes());
        for (tag, body) in extra {
            v.extend_from_slice(*tag);
            v.extend_from_slice(&(body.len() as u64).to_be_bytes());
            v.extend_from_slice(body);
        }
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(4 + payload.len() as u64).to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn zero_sample_rate_keeps_default_time_base() {
        let f = build_caf_desc(0.0, b"lpcm", 0, 2, 1, 1, 16, &[], &[1, 2, 3, 4]);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("z.caf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 0);
        // avpriv_set_pts_info(st, 64, 1, 0) is ignored: the default stays.
        assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.time_base, AVRational::new(0, 1));
    }

    #[test]
    fn unknown_chunk_with_negative_size_is_invalid() {
        // Upstream's default chunk case falls through to the 'free' case,
        // which rejects a negative size when no data chunk was seen yet.
        let mut v = build_caf_desc(8000.0, b"lpcm", 0, 2, 1, 1, 16, &[], &[1, 2]);
        let data_at = v.windows(4).position(|w| w == b"data").unwrap();
        let mut chunk = Vec::new();
        chunk.extend_from_slice(b"junk");
        chunk.extend_from_slice(&(-1i64).to_be_bytes());
        v.splice(data_at..data_at, chunk);
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("j.caf");
        let mut io = MemoryIo::from_slice(&v);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn pakt_index_merges_equal_timestamps() {
        // The first packet has 0 frames, so both index entries share
        // timestamp 0: av_add_index_entry() merges them, keeping the later
        // position in the single entry.
        let mut pakt = Vec::new();
        pakt.extend_from_slice(&2u64.to_be_bytes()); // packets
        pakt.extend_from_slice(&4u64.to_be_bytes()); // valid frames
        pakt.extend_from_slice(&0u32.to_be_bytes()); // priming
        pakt.extend_from_slice(&0u32.to_be_bytes()); // remainder
        pakt.extend_from_slice(&[0x02, 0x00, 0x02, 0x04]); // (2B,0F), (2B,4F)
        let f = build_caf_desc(
            8000.0,
            b"a\0s\0",
            0,
            0,
            0,
            1,
            0,
            &[(b"pakt", &pakt)],
            &[1, 2, 3, 4],
        );
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("m.caf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.state().index.len(), 1);
        assert_eq!(d.state().index[0], (2, 0));
        assert_eq!(ctx.streams[0].duration, 4);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 2);
        assert_eq!(p.duration, 4);
    }

    #[test]
    fn pakt_remainder_beyond_last_packet_is_ignored() {
        // duration (10 frames) >= remainder (5), but remainder > the last
        // packet's frame count (1), so it is dropped instead of rejected.
        let mut pakt = Vec::new();
        pakt.extend_from_slice(&10u64.to_be_bytes()); // packets
        pakt.extend_from_slice(&10u64.to_be_bytes()); // valid frames
        pakt.extend_from_slice(&0u32.to_be_bytes()); // priming
        pakt.extend_from_slice(&5u32.to_be_bytes()); // remainder
        let f = build_caf_desc(
            8000.0,
            b"lpcm",
            0,
            2,
            1,
            1,
            16,
            &[(b"pakt", &pakt)],
            &[0u8; 20],
        );
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("r.caf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.state().remainder, 0);
        assert_eq!(ctx.streams[0].duration, 10);
    }

    #[test]
    fn opus_multichannel_kuki_is_patchwelcome() {
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new("o.caf");
        ctx.new_stream();
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_OPUS;
        ctx.streams[0].codecpar.ch_layout.nb_channels = 3;
        let mut io = MemoryIo::from_slice(&[]);
        assert_eq!(
            d.read_kuki_chunk(&mut ctx, &mut io, 0).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
    }
}
