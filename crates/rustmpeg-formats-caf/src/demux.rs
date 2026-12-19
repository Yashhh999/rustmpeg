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
//! - `chan` layouts expressed as channel descriptions
//!   (`kCAFChannelLayoutTag_UseChannelDescriptions`) are parsed and retyped
//!   canonically like upstream. `AVCodecParameters.ch_layout` only carries a
//!   native mask + count, so a layout that stays custom is kept in
//!   [`CafDemuxState::chan_layout`] (full order + per-channel ids) while
//!   `ch_layout` keeps just the channel count.
//! - `AvioRead` has no seekability flag, so [`CafDemuxer`] carries it
//!   ([`CafDemuxer::set_seekable`], default seekable). For non-seekable
//!   input upstream breaks out of the chunk loop after `data` and does not
//!   skip the data chunk there; both behaviours are modelled.
//! - `strict_std_compliance` is not modelled: excess channel descriptions
//!   are always capped (the default `FF_COMPLIANCE_NORMAL` behaviour).
//! - `need_parsing = AVSTREAM_PARSE_HEADERS` for non-intra codecs is a
//!   parser-layer behaviour; this port has no parser pipeline.

use crate::caf::{
    btag, caf_codec_get_id, chan_tag_to_mask, ltag, mov_get_lpcm_codec_id,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::intreadwrite::{av_rb16, av_rb32, av_rb64, av_rl32};
use rustmpeg_util::{
    av_dict_set, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVChannelCustom, AVChannelLayout,
    AVPacket, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL, AV_CHANNEL_ORDER_CUSTOM,
};
use rustmpeg_util::pkt_flag;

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
    /// Full layout decoded from a `chan` chunk's channel descriptions
    /// (post `av_channel_layout_retype(CANONICAL)`), including orders that
    /// `AVCodecParameters.ch_layout` cannot hold.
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

fn read_u8(io: &mut dyn AvioRead) -> Result<u8, i32> {
    let mut b = [0u8; 1];
    read_exact(io, &mut b)?;
    Ok(b[0])
}

fn read_rb24(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 3];
    read_exact(io, &mut b)?;
    Ok(((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32)
}

fn read_rb32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(av_rb32(&b))
}

fn read_rl32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(av_rl32(&b))
}

fn read_rb64(io: &mut dyn AvioRead) -> Result<u64, i32> {
    let mut b = [0u8; 8];
    read_exact(io, &mut b)?;
    Ok(av_rb64(&b))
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
fn mp4_descr_len(io: &mut dyn AvioRead) -> Result<i64, i32> {
    let mut len: i64 = 0;
    for _ in 0..4 {
        let c = read_u8(io)?;
        len = (len << 7) | i64::from(c & 0x7f);
        if c & 0x80 == 0 {
            break;
        }
    }
    Ok(len)
}

/// `avio_r8`: returns 0 at EOF or on error (C semantics).
fn read_byte(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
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
        let b = read_byte(io);
        if b == 0 {
            return String::from_utf8_lossy(&out).into_owned();
        }
        out.push(b);
    }
    // Buffer full: avio_get_str keeps reading until the terminator.
    while read_byte(io) != 0 {}
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_flac_block_header(buf: &[u8; 4]) -> (bool, u8, u32) {
    let last = buf[0] & 0x80 != 0;
    let ty = buf[0] & 0x7f;
    let size = ((buf[1] as u32) << 16) | ((buf[2] as u32) << 8) | buf[3] as u32;
    (last, ty, size)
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

    fn read_desc_chunk(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        let st_idx = ctx.streams.len() - 1;
        let sample_rate_f = f64::from_bits(read_rb64(io)?);
        let sample_rate = if sample_rate_f.is_nan() || sample_rate_f < 0.0 {
            0
        } else if sample_rate_f > i32::MAX as f64 {
            i32::MAX
        } else {
            sample_rate_f as i32
        };
        let codec_tag = read_rl32(io)?;
        let flags = read_rb32(io)?;
        let bytes_per_packet = read_rb32(io)? as i32;
        let frames_per_packet = read_rb32(io)? as i32;
        let channels = read_rb32(io)? as i32;
        let bits = read_rb32(io)? as i32;

        self.state.bytes_per_packet = bytes_per_packet;
        self.state.frames_per_packet = frames_per_packet;

        let bit_rate = if frames_per_packet > 0 && bytes_per_packet > 0 {
            (i128::from(sample_rate.max(0)) * i128::from(bytes_per_packet) * 8
                / i128::from(frames_per_packet)) as i64
        } else {
            0
        };
        let codec_id = if codec_tag == ltag(b'l', b'p', b'c', b'm') {
            mov_get_lpcm_codec_id(bits, ((flags as i32) ^ 0x2) | 0x4)
        } else {
            caf_codec_get_id(codec_tag)
        };
        let st = &mut ctx.streams[st_idx];
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.codec_tag = codec_tag;
        st.codecpar.block_align = bytes_per_packet;
        st.codecpar.frame_size = if frames_per_packet != 1 { frames_per_packet } else { 0 };
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.bits_per_coded_sample = bits;
        st.codecpar.bit_rate = bit_rate;
        st.codecpar.codec_id = codec_id;
        if bytes_per_packet < 0 || frames_per_packet < 0 || channels < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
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
            if read_u8(io)? != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _flags = read_rb24(io)?;
            let mut buf4 = [0u8; 4];
            read_exact(io, &mut buf4)?;
            if &buf4 != b"dfLa" {
                return Err(AVERROR_INVALIDDATA);
            }
            if read_u8(io)? != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _flags = read_rb24(io)?;
            let mut block_hdr = [0u8; 4];
            read_exact(io, &mut block_hdr)?;
            let (last, ty, sz) = parse_flac_block_header(&block_hdr);
            if ty != 0 || sz as usize != FLAC_STREAMINFO_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut extra = vec![0u8; FLAC_STREAMINFO_SIZE];
            read_exact(io, &mut extra)?;
            ctx.streams[0].codecpar.extradata = extra;
            if !last {
                // Upstream warns about ignored non-STREAMINFO blocks and
                // stops reading the cookie; skip the rest.
                let consumed = 4 + 4 + 4 + 4 + FLAC_STREAMINFO_SIZE as i64;
                skip(io, size - consumed)?;
            } else {
                let consumed = 4 + 4 + 4 + 4 + FLAC_STREAMINFO_SIZE as i64;
                skip(io, size - consumed)?;
            }
        } else if codec_id == AV_CODEC_ID_OPUS {
            if ctx.streams[0].codecpar.ch_layout.nb_channels > 2 {
                return Err(-0x3f5b_a3a1); // AVERROR_PATCHWELCOME
            }
            let mut extra = [0u8; 19];
            extra[0..4].copy_from_slice(&btag(b'O', b'p', b'u', b's').to_be_bytes());
            extra[4..8].copy_from_slice(&btag(b'H', b'e', b'a', b'd').to_be_bytes());
            extra[8] = 1;
            extra[9] = ctx.streams[0].codecpar.ch_layout.nb_channels as u8;
            extra[10..12]
                .copy_from_slice(&(ctx.streams[0].codecpar.initial_padding as u16).to_le_bytes());
            extra[12..16].copy_from_slice(&(ctx.streams[0].codecpar.sample_rate as u32).to_le_bytes());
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
        let mut num_packets = read_rb64(io)? as i64;
        if num_packets < 0 || num_packets > i64::from(i32::MAX) / 24 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_frames_raw = read_rb64(io)? as i64;
        let priming = read_rb32(io)?;
        let remainder = read_rb32(io)?;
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
                    let bpf = i64::from(self.state.bytes_per_packet);
                    let fpp = i64::from(self.state.frames_per_packet);
                    if bpf <= 0 || fpp <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let nbf = ctx.streams[0].nb_frames;
                    num_packets = nbf / fpp + i64::from(nbf % fpp != 0);
                }
                let lim = self.state.bytes_per_packet.max(self.state.frames_per_packet) as i64;
                if lim > 0 && num_packets > i64::MAX / lim {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            let frames = i64::from(self.state.frames_per_packet)
                .saturating_mul(num_packets);
            ctx.streams[0].duration = frames - i64::from(priming);
            pos = i64::from(self.state.bytes_per_packet).saturating_mul(num_packets);
        } else {
            ctx.streams[0].duration = self.state.frame_cnt;
            self.state.index.clear();
            for _ in 0..num_packets {
                if io.avio_eof() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.state.index.push((pos, ctx.streams[0].duration));
                if self.state.bytes_per_packet > 0 {
                    pos += i64::from(self.state.bytes_per_packet);
                } else {
                    pos += mp4_descr_len(io)?;
                }
                if self.state.frames_per_packet > 0 {
                    nb_frames = self.state.frames_per_packet;
                } else {
                    nb_frames = mp4_descr_len(io)? as i32;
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

    fn read_info_chunk(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, size: i64) -> Result<(), i32> {
        let nb_entries = read_rb32(io)?;
        if 3 * u64::from(nb_entries) > size.max(0) as u64 {
            return Ok(());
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
            let _ = av_dict_set(&mut ctx.metadata, Some(key.as_str()), Some(value.as_str()), 0);
        }
        Ok(())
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
        let layout_tag = read_rb32(io)?;
        let bitmap = read_rb32(io)?;
        let mut num_descr = read_rb32(io)?;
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
                    let label = read_rb32(io)?; // mChannelLabel
                    let _flags = read_rb32(io)?; // mChannelFlags
                    let _c0 = read_rl32(io)?; // mCoordinates[0]
                    let _c1 = read_rl32(io)?; // mCoordinates[1]
                    let _c2 = read_rl32(io)?; // mCoordinates[2]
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
            }
        } else if layout_tag & 0xFFFF != 0 {
            let nb = (layout_tag & 0xFFFF) as i32;
            if par.ch_layout.nb_channels == 0 {
                par.ch_layout.nb_channels = nb;
            }
            if nb == par.ch_layout.nb_channels {
                if let Some(mask) = chan_tag_to_mask(layout_tag) {
                    par.ch_layout.mask = mask;
                    par.ch_layout.nb_channels = mask.count_ones() as i32;
                }
            }
        }
        skip(io, size - 12)?;
        if ret < 0 {
            Err(ret)
        } else {
            Ok(())
        }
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
        let size = read_rb64(io)?;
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
            if io.avio_tell() + 12 > io.avio_size() && io.avio_size() > 0 {
                break;
            }
            let mut tagb = [0u8; 4];
            let n = io.avio_read(&mut tagb)?;
            if n < 4 {
                break;
            }
            let sz = read_rb64(io)? as i64;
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
                self.read_kuki_chunk(ctx, io, sz)?;
            } else if tag == btag(b'p', b'a', b'k', b't') {
                self.read_pakt_chunk(ctx, io, sz)?;
            } else if tag == btag(b'i', b'n', b'f', b'o') {
                self.read_info_chunk(ctx, io, sz)?;
            } else if tag == btag(b'f', b'r', b'e', b'e') {
                if sz < 0 && found_data {
                    break;
                }
                if sz < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                // unknown chunk: falls through to the skip logic below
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
                ctx.streams[0].nb_frames = (self.state.data_size / i64::from(self.state.bytes_per_packet))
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
        ctx.streams[0].time_base = AVRational::new(1, sr);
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
            if self.state.bytes_per_packet <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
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
            let limit = if self.state.data_size >= 0 { self.state.data_size } else { i64::MAX };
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
        io.avio_seek(pos + self.state.data_start, 0).map_err(|_| -1)?;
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
        assert_eq!(CafDemuxer::probe_bytes(b"caff\0\0\0\0desc\0\0\0\0\0\0\0\x20"), 0);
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
        v.extend_from_slice(b"a\x00s\x00" ); // bogus codec tag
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
    fn info_chunk_metadata() {        let mut v = build_caf_pcm(&[1, 2]);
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
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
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
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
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
        d.read_info_chunk(&mut ctx, &mut io, size).unwrap();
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
        let preamble: [u8; 12] = [
            0, 0, 0, 12, b'a', b'l', b'a', b'c', 0x11, 0x22, 0x33, 0x44,
        ];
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
        d.read_kuki_chunk(&mut ctx, &mut io, kuki.len() as i64).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&36u32.to_be_bytes());
        expected.extend_from_slice(b"alac");
        expected.extend_from_slice(&0u32.to_be_bytes());
        expected.extend_from_slice(&preamble);
        expected.extend_from_slice(&tail);
        assert_eq!(ctx.streams[0].codecpar.extradata, expected);
        assert_eq!(io.avio_tell(), 24);
    }
}
