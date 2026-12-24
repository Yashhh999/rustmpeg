//! AIFF / AIFF-C demuxer — port of `libavformat/aiffdec.c`
//! (`aiff_probe`, `get_tag`, `get_meta`, `get_aiff_header`,
//! `aiff_read_header`, `aiff_read_packet`) plus `ff_pcm_read_seek`.
//!
//! Scope notes:
//! - PCM / float PCM / A-law / mu-law / ADPCM / GSM / QDM / QCELP tag
//!   mapping and block_align/duration rules are ported verbatim, including
//!   `ff_codec_get_id`'s case-insensitive fourcc fallback (`ff_toupper4`)
//!   and `av_get_audio_frame_duration2`'s exact-bits-per-sample branch.
//! - The `ID3 ` chunk is parsed with the local `id3v2.c` port: tag metadata
//!   goes into `ctx.metadata` (upstream `s->metadata`), APIC frames create
//!   attached-picture streams (`AVStream::attached_pic`) and CHAP frames
//!   create chapters, exactly like `aiff_read_header`'s `ff_id3v2_read` /
//!   `ff_id3v2_parse_apic` / `ff_id3v2_parse_chapters` calls.
//! - `NAME`/`AUTH`/`(c) `/`ANNO` metadata goes into `ctx.metadata`
//!   (upstream `s->metadata`), exactly like the `ID3 ` chunk metadata.
//! - `ff_replaygain_export(st, s->metadata)` runs when the chunk loop ends
//!   normally (upstream's path before `got_sound:`, so an early `goto
//!   got_sound` from a late `COMM`, `APCM`, zero tag or EOF skips it).
//!   Upstream attaches the payload as `AV_PKT_DATA_REPLAYGAIN` coded side
//!   data on the stream; the local `AVCodecParameters` has no coded side
//!   data, so it is exposed as [`AiffDemuxer::replaygain`].
//! - `CHAN` handling covers native-layout tags (canonicalized exactly like
//!   `ff_mov_read_chan`) and bitmap layouts; custom channel descriptions and
//!   non-native layout orderings are skipped because the local
//!   `ChannelLayout` only carries a mask + channel count.

use crate::aiff::{
    aiff_bit_rate, aiff_codec_get_id, aiff_codec_get_id_bps, audio_frame_duration, bits_per_sample,
    chan_layout_tag_to_mask, tag,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_format_core::replaygain::{ff_replaygain_export, AVReplayGain};
use rustmpeg_util::intreadwrite::{av_rb16, av_rb32, av_rb64, av_rl32};
use rustmpeg_util::{AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, pkt_flag};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

const AIFF: u32 = 0;
const AIFF_C_VERSION1: u32 = 0xA280_5140;

const TAG_FORM: u32 = tag(b'F', b'O', b'R', b'M');
const TAG_AIFF: u32 = tag(b'A', b'I', b'F', b'F');
const TAG_AIFC: u32 = tag(b'A', b'I', b'F', b'C');
const TAG_COMM: u32 = tag(b'C', b'O', b'M', b'M');
const TAG_ID3: u32 = tag(b'I', b'D', b'3', b' ');
const TAG_FVER: u32 = tag(b'F', b'V', b'E', b'R');
const TAG_NAME: u32 = tag(b'N', b'A', b'M', b'E');
const TAG_AUTH: u32 = tag(b'A', b'U', b'T', b'H');
const TAG_COPY: u32 = tag(b'(', b'c', b')', b' ');
const TAG_ANNO: u32 = tag(b'A', b'N', b'N', b'O');
const TAG_SSND: u32 = tag(b'S', b'S', b'N', b'D');
const TAG_WAVE: u32 = tag(b'w', b'a', b'v', b'e');
const TAG_CHAN: u32 = tag(b'C', b'H', b'A', b'N');
const TAG_APCM: u32 = tag(b'A', b'P', b'C', b'M');
const TAG_APPL: u32 = tag(b'A', b'P', b'P', b'L');
const TAG_STOC: u32 = tag(b's', b't', b'o', b'c');

/// `AIFFInputContext` (data_end, block_duration) plus cursor bookkeeping.
#[derive(Debug, Default)]
pub struct AiffDemuxState {
    pub data_end: i64,
    pub block_duration: i32,
    /// Absolute offset of the first sound data byte (`offset` in C).
    pub data_start: i64,
    pts_accum: i64,
    started: bool,
}

/// AIFF / AIFF-C demuxer.
#[derive(Debug, Default)]
pub struct AiffDemuxer {
    state: AiffDemuxState,
    /// `ff_replaygain_export(st, s->metadata)` result (upstream attaches
    /// `AV_PKT_DATA_REPLAYGAIN` coded side data to the stream; the local
    /// `AVCodecParameters` has no coded side data field).
    pub replaygain: Option<AVReplayGain>,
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

fn read_rb16(io: &mut dyn AvioRead) -> Result<u16, i32> {
    let mut b = [0u8; 2];
    read_exact(io, &mut b)?;
    Ok(av_rb16(&b))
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

/// `get_meta`: read `size` bytes and `av_dict_set(&s->metadata, key, str, 0)`.
/// The value is a C string, so it stops at the first NUL byte; the remainder
/// of the chunk is skipped.
fn get_meta(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    key: &str,
    mut size: i64,
) -> Result<(), i32> {
    if size < 0 || size as u64 >= usize::MAX as u64 {
        return skip(io, size);
    }
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0u8; 4096];
    let mut remaining = size;
    while remaining > 0 {
        let want = remaining.min(buf.len() as i64) as usize;
        let n = io.avio_read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
        remaining -= n as i64;
    }
    size = remaining;
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    let val = String::from_utf8_lossy(&data[..end]).into_owned();
    rustmpeg_util::av_dict_set(&mut ctx.metadata, Some(key), Some(&val), 0);
    skip(io, size)
}

impl AiffDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `aiff_probe`: `FORM` + RB32 size >= 4 + `AIFF`/`AIFC` -> 100.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 12 {
            return 0;
        }
        if &data[0..4] != b"FORM" {
            return 0;
        }
        let size = av_rb32(&data[4..8]);
        if size < 4 {
            return 0;
        }
        if &data[8..10] == b"AI" && &data[10..11] == b"F" && (data[11] == b'F' || data[11] == b'C') {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    /// `get_tag`: little-endian fourcc + big-endian 32-bit size.
    fn get_tag(io: &mut dyn AvioRead, tag: &mut u32) -> Result<i64, i32> {
        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }
        *tag = read_rl32(io)?;
        let size = read_rb32(io)?;
        Ok(i64::from(size))
    }

    /// `get_aiff_header`: returns the COMM frame count (as i64) or error.
    fn get_aiff_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        mut size: i64,
        version: u32,
    ) -> Result<i64, i32> {
        if size & 1 != 0 {
            size += 1;
        }
        let channels = read_rb16(io)? as i32;
        let num_frames = read_rb32(io)?;
        let bits = read_rb16(io)? as i32;
        let exp = i32::from(read_rb16(io)?) - 16383 - 63;
        let val = read_rb64(io)?;
        if !(-63..=63).contains(&exp) {
            return Err(AVERROR_INVALIDDATA);
        }
        let sample_rate: i32 = if exp >= 0 {
            (val.wrapping_shl(exp as u32)) as i32
        } else {
            let shift = (-exp) as u32;
            let round = 1u64 << (shift - 1);
            (val.wrapping_add(round) >> shift) as i32
        };
        if sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if size < 18 {
            return Err(AVERROR_INVALIDDATA);
        }
        size -= 18;

        let mut version = version;
        let mut block_duration = 0i32;
        {
            let par = &mut ctx.streams[0].codecpar;
            par.codec_type = AVMEDIA_TYPE_AUDIO;
            if par.ch_layout.nb_channels != 0 && par.ch_layout.nb_channels != channels {
                return Err(AVERROR_INVALIDDATA);
            }
            par.ch_layout.nb_channels = channels;
            par.bits_per_coded_sample = bits;
            par.sample_rate = sample_rate;

            // AIFF-C compression type.
            if size < 4 {
                version = AIFF;
            } else if version == AIFF_C_VERSION1 {
                let tag = read_rl32(io)?;
                par.codec_tag = tag;
                par.codec_id = aiff_codec_get_id(tag);
                size -= 4;
            }

            if version != AIFF_C_VERSION1 || par.codec_id == AV_CODEC_ID_PCM_S16BE {
                par.codec_id = aiff_codec_get_id_bps(par.bits_per_coded_sample);
                par.bits_per_coded_sample = bits_per_sample(par.codec_id);
                block_duration = 1;
            } else {
                match par.codec_id {
                    AV_CODEC_ID_PCM_F32BE
                    | AV_CODEC_ID_PCM_F64BE
                    | AV_CODEC_ID_PCM_S16LE
                    | AV_CODEC_ID_PCM_ALAW
                    | AV_CODEC_ID_PCM_MULAW => block_duration = 1,
                    AV_CODEC_ID_ADPCM_IMA_QT => par.block_align = 34 * channels,
                    AV_CODEC_ID_MACE3 => par.block_align = 2 * channels,
                    AV_CODEC_ID_ADPCM_G726LE => {
                        par.bits_per_coded_sample = 5;
                        par.block_align = channels;
                    }
                    AV_CODEC_ID_ADPCM_IMA_WS
                    | AV_CODEC_ID_ADPCM_G722
                    | AV_CODEC_ID_MACE6
                    | AV_CODEC_ID_CBD2_DPCM
                    | AV_CODEC_ID_SDX2_DPCM => par.block_align = channels,
                    AV_CODEC_ID_GSM => par.block_align = 33,
                    AV_CODEC_ID_G728 => par.block_align = 5,
                    AV_CODEC_ID_ADPCM_N64 => par.block_align = 9,
                    _ => block_duration = 1,
                }
                if par.block_align > 0 {
                    block_duration = audio_frame_duration(
                        par.codec_id,
                        channels,
                        par.block_align,
                        par.bits_per_coded_sample,
                        par.block_align,
                    );
                }
            }

            if par.block_align == 0 {
                par.block_align = (bits_per_sample(par.codec_id) * channels) >> 3;
            }
            if block_duration != 0 {
                par.bit_rate = aiff_bit_rate(sample_rate, par.block_align, block_duration);
            }
        }
        self.state.block_duration = block_duration;
        if size > 0 {
            skip(io, size)?;
        }
        Ok(i64::from(num_frames))
    }

    /// `ff_mov_read_chan` subset (used by AIFF `CHAN` chunk).
    fn read_chan(
        par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
        io: &mut dyn AvioRead,
        size: i64,
    ) -> Result<(), i32> {
        if size < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let layout_tag = read_rb32(io)?;
        let bitmap = read_rb32(io)?;
        let num_descr = read_rb32(io)?;
        let body = size - 12;
        if u64::from(num_descr) * 20 > body as u64 {
            skip(io, body)?;
            return Ok(());
        }
        // UseDescriptions (0) uses custom channel ordering which the
        // mask-based ChannelLayout cannot represent; skip descriptors.
        if layout_tag == 0 {
            skip(io, body)?;
            return Ok(());
        }
        if layout_tag == 0x10000 {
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
                if let Some(mask) = chan_layout_tag_to_mask(layout_tag) {
                    par.ch_layout.mask = mask;
                    par.ch_layout.nb_channels = mask.count_ones() as i32;
                }
            }
        }
        skip(io, body)?;
        Ok(())
    }
}

impl InputFormat for AiffDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "aiff"
    }

    fn long_name(&self) -> &'static str {
        "Audio IFF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tag = 0u32;
        let mut filesize = Self::get_tag(io, &mut tag)?;
        if filesize < 4 || tag != TAG_FORM {
            return Err(AVERROR_INVALIDDATA);
        }
        let type_tag = read_rl32(io)?;
        let mut version = AIFF_C_VERSION1;
        if type_tag == TAG_AIFF {
            version = AIFF;
        } else if type_tag != TAG_AIFC {
            return Err(AVERROR_INVALIDDATA);
        }
        filesize -= 4;
        ctx.new_stream();

        let mut offset: i64 = 0;
        self.state.data_end = 0;
        self.state.data_start = 0;
        self.state.block_duration = 0;
        self.state.pts_accum = 0;
        self.replaygain = None;
        // Set by the `goto got_sound` branches; those skip the upstream
        // `ff_replaygain_export()` call that sits between the loop and the
        // `got_sound:` label.
        let mut early_got_sound = false;

        'chunks: while filesize > 0 {
            let size_res = Self::get_tag(io, &mut tag);
            let size = match size_res {
                Ok(s) => s,
                Err(_) => {
                    if offset > 0 && ctx.streams[0].codecpar.block_align > 0 {
                        early_got_sound = true;
                        break 'chunks;
                    }
                    return Err(AVERROR_INVALIDDATA);
                }
            };
            let padding = size & 1;
            filesize -= size + 8;

            match tag {
                TAG_COMM => {
                    let nf = self.get_aiff_header(ctx, io, size, version)?;
                    ctx.streams[0].nb_frames = nf;
                    if offset > 0 {
                        early_got_sound = true;
                        break 'chunks;
                    }
                }
                TAG_ID3 => {
                    // aiffdec.c: parse the ID3 chunk, materialize APIC
                    // pictures and CHAP chapters, then skip to the chunk end.
                    let position = io.avio_tell();
                    let id3v2_extra_meta = crate::id3v2::id3v2_read(
                        io,
                        crate::id3v2::ID3V2_DEFAULT_MAGIC,
                        &mut ctx.metadata,
                        size,
                    );
                    if !id3v2_extra_meta.is_empty() {
                        crate::id3v2::parse_apic(ctx, &id3v2_extra_meta)?;
                        crate::id3v2::parse_chapters(ctx, &id3v2_extra_meta)?;
                    }
                    let end = position + size;
                    let now = io.avio_tell();
                    if end > now {
                        skip(io, end - now)?;
                    }
                }
                TAG_FVER => {
                    version = read_rb32(io)?;
                }
                TAG_NAME => {
                    get_meta(ctx, io, "title", size)?;
                }
                TAG_AUTH => {
                    get_meta(ctx, io, "author", size)?;
                }
                TAG_COPY => {
                    get_meta(ctx, io, "copyright", size)?;
                }
                TAG_ANNO => {
                    get_meta(ctx, io, "comment", size)?;
                }
                TAG_SSND => {
                    if size < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.state.data_end = io.avio_tell() + size;
                    let data_offset = read_rb32(io)? as i64;
                    let _block_size = read_rb32(io)?;
                    offset = data_offset + io.avio_tell();
                    // All AvioRead implementations in this port are
                    // seekable; the non-seekable early-exit branch is
                    // therefore unreachable here.
                    skip(io, size - 8)?;
                }
                TAG_WAVE => {
                    if size > (1i64 << 30) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut extra = vec![0u8; size.max(0) as usize];
                    read_exact(io, &mut extra)?;
                    let par = &mut ctx.streams[0].codecpar;
                    par.extradata = extra;
                    if (par.codec_id == AV_CODEC_ID_QDMC || par.codec_id == AV_CODEC_ID_QDM2)
                        && size >= 12 * 4
                        && par.block_align == 0
                    {
                        let e = &par.extradata;
                        par.block_align = i32::from_be_bytes([
                            e[11 * 4],
                            e[11 * 4 + 1],
                            e[11 * 4 + 2],
                            e[11 * 4 + 3],
                        ]);
                        self.state.block_duration = i32::from_be_bytes([
                            e[9 * 4],
                            e[9 * 4 + 1],
                            e[9 * 4 + 2],
                            e[9 * 4 + 3],
                        ]);
                    } else if par.codec_id == AV_CODEC_ID_QCELP {
                        let rate = if size >= 25 { par.extradata[24] } else { 0 };
                        par.block_align = if rate == b'H' { 17 } else { 35 };
                        self.state.block_duration = 160;
                        par.bit_rate = i64::from(par.sample_rate)
                            * i64::from(par.block_align << 3)
                            / i64::from(self.state.block_duration);
                    }
                }
                TAG_CHAN => {
                    Self::read_chan(&mut ctx.streams[0].codecpar, io, size)?;
                }
                TAG_APCM => {
                    let par = &mut ctx.streams[0].codecpar;
                    par.codec_id = AV_CODEC_ID_ADPCM_XA;
                    self.state.data_end = io.avio_tell() + size;
                    offset = io.avio_tell() + 8;
                    let _unknown = read_rb32(io)?;
                    par.block_align = read_rb32(io)? as i32;
                    early_got_sound = true;
                    break 'chunks;
                }
                TAG_APPL => {
                    let mut remaining = size;
                    if remaining > 4 {
                        let chunk = read_rl32(io)?;
                        remaining -= 4;
                        if chunk == TAG_STOC {
                            let len = read_u8(io)? as i64;
                            remaining -= 1;
                            if len == 11 && remaining > 11 {
                                let mut c = [0u8; 11];
                                read_exact(io, &mut c)?;
                                remaining -= 11;
                                if &c == b"VADPCMCODES" {
                                    let n = remaining.max(0) as usize;
                                    let mut extra = vec![0u8; n];
                                    read_exact(io, &mut extra)?;
                                    ctx.streams[0].codecpar.extradata = extra;
                                    remaining = 0;
                                }
                            }
                        }
                    }
                    skip(io, remaining)?;
                }
                0 => {
                    if offset > 0 && ctx.streams[0].codecpar.block_align > 0 {
                        early_got_sound = true;
                        break 'chunks;
                    }
                    skip(io, size)?;
                }
                _ => {
                    skip(io, size)?;
                }
            }

            if padding != 0 {
                filesize -= 1;
                skip(io, 1)?;
            }
        }

        // ff_replaygain_export(st, s->metadata); upstream runs this after
        // the chunk loop normally ends, before the `got_sound:` label.
        if !early_got_sound {
            self.replaygain = ff_replaygain_export(ctx.metadata.as_ref());
        }

        // got_sound:
        {
            let par = &mut ctx.streams[0].codecpar;
            if par.block_align == 0 && par.codec_id == AV_CODEC_ID_QCELP {
                par.block_align = 35;
            } else if par.block_align <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if self.state.block_duration < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let sr = ctx.streams[0].codecpar.sample_rate;
        let nb_frames = ctx.streams[0].nb_frames;
        ctx.streams[0].time_base = AVRational::new(1, sr);
        ctx.streams[0].start_time = 0;
        ctx.streams[0].duration = nb_frames.saturating_mul(i64::from(self.state.block_duration));
        ctx.format_name = "aiff".to_string();
        ctx.format_long_name = "Audio IFF".to_string();
        io.avio_seek(offset, 0)?;
        self.state.data_start = offset;
        self.state.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let start = io.avio_tell();
        let max_size = self.state.data_end - start;
        if max_size <= 0 {
            return Err(AVERROR_EOF);
        }
        let st = &ctx.streams[0];
        let ba = st.codecpar.block_align;
        if ba == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut size: i64 = match st.codecpar.codec_id {
            AV_CODEC_ID_ADPCM_IMA_QT
            | AV_CODEC_ID_GSM
            | AV_CODEC_ID_QDM2
            | AV_CODEC_ID_QCELP => i64::from(ba),
            _ => i64::from((4096 / ba) * ba),
        };
        if size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        size = max_size.min(size);
        if size <= 0 {
            return Err(AVERROR_EOF);
        }
        let mut buf = vec![0u8; size as usize];
        let n = io.avio_read(&mut buf)?;
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        buf.truncate(n);
        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pos = start;
        pkt.pts = self.state.pts_accum;
        pkt.dts = self.state.pts_accum;
        pkt.duration = (n as i64 / i64::from(ba)) * i64::from(self.state.block_duration);
        pkt.time_base = st.time_base;
        pkt.flags = pkt_flag::KEY;
        self.state.pts_accum += pkt.duration;
        Ok(pkt)
    }

    /// `read_seek = ff_pcm_read_seek` (`libavformat/pcm.c`) for time-based
    /// seeks; `data_offset` is the sound data start (upstream sets
    /// `ffformatcontext(s)->data_offset` to the first packet position). The
    /// local `InputFormat` callback has no `AVSEEK_FLAG_*` argument, so the
    /// PCM seek runs with `flags = 0` (round up).
    ///
    /// `by_bytes` is the framework's `AVSEEK_FLAG_BYTE` path (`seek.c` handles
    /// it before calling `read_seek` upstream): seek relative to the sound
    /// data start, block-aligned, as before.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            let st = ctx.streams.first().ok_or(-22)?;
            let ba = i64::from(st.codecpar.block_align);
            if ba <= 0 {
                return Err(-22);
            }
            let aligned = (ts.max(0) / ba) * ba;
            let target = self.state.data_start.saturating_add(aligned);
            if target > self.state.data_end {
                return Err(-22);
            }
            io.avio_seek(target, 0)?;
            self.state.pts_accum = (aligned / ba) * i64::from(self.state.block_duration);
            return Ok(());
        }
        let cur_dts =
            crate::pcm::ff_pcm_read_seek(ctx, io, 0, ts, 0, self.state.data_start)?;
        self.state.pts_accum = cur_dts;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn build_aiff_pcm16_mono(samples: &[i16]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"FORM");
        v.extend_from_slice(&0u32.to_be_bytes()); // patched by caller ignored
        v.extend_from_slice(b"AIFF");
        v.extend_from_slice(b"COMM");
        v.extend_from_slice(&18u32.to_be_bytes());
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        v.extend_from_slice(&16u16.to_be_bytes());
        v.extend_from_slice(&0x400Bu16.to_be_bytes()); // 8000 Hz (80-bit extended)
        v.extend_from_slice(&0xFA00_0000_0000_0000u64.to_be_bytes());
        v.extend_from_slice(b"SSND");
        v.extend_from_slice(&((samples.len() * 2 + 8) as u32).to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        for s in samples {
            v.extend_from_slice(&s.to_be_bytes());
        }
        let form_size = (v.len() - 8) as u32;
        v[4..8].copy_from_slice(&form_size.to_be_bytes());
        v
    }

    #[test]
    fn probe_scores() {
        let f = build_aiff_pcm16_mono(&[1, 2, 3, 4]);
        assert_eq!(AiffDemuxer::probe_bytes(&f), 100);
        assert_eq!(AiffDemuxer::probe_bytes(b"FORM\0\0\0\x03AIFF"), 0);
        assert_eq!(AiffDemuxer::probe_bytes(b"RIFF\0\0\0\x03WAVE"), 0);
        assert_eq!(AiffDemuxer::probe_bytes(&f[..8]), 0);
    }

    #[test]
    fn header_and_packets() {
        let f = build_aiff_pcm16_mono(&[1, -2, 3, -4]);
        let mut d = AiffDemuxer::new();
        let mut ctx = AVFormatContext::new("t.aiff");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S16BE);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.bits_per_coded_sample, 16);
        assert_eq!(st.codecpar.block_align, 2);
        assert_eq!(st.codecpar.bit_rate, 128000);
        assert_eq!(st.nb_frames, 4);
        assert_eq!(st.duration, 4);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 8);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 4);
        assert_eq!(p.stream_index, 0);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn metadata_and_multichannel() {
        // AIFF-C with sowt, metadata, 5.1 CHAN chunk.
        let mut v = Vec::new();
        v.extend_from_slice(b"FORM");
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(b"AIFC");
        v.extend_from_slice(b"FVER");
        v.extend_from_slice(&4u32.to_be_bytes());
        v.extend_from_slice(&AIFF_C_VERSION1.to_be_bytes());
        v.extend_from_slice(b"NAME");
        v.extend_from_slice(&6u32.to_be_bytes());
        v.extend_from_slice(b"hello\0");
        v.extend_from_slice(b"COMM");
        v.extend_from_slice(&24u32.to_be_bytes());
        v.extend_from_slice(&6u16.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&16u16.to_be_bytes());
        v.extend_from_slice(&0x400Bu16.to_be_bytes());
        v.extend_from_slice(&0xFA00_0000_0000_0000u64.to_be_bytes());
        v.extend_from_slice(b"sowt");
        v.extend_from_slice(&0u16.to_be_bytes());
        let chan = crate::aiff::chan_payload(crate::aiff::layout_masks::FIVE_POINT_ONE_BACK);
        v.extend_from_slice(b"CHAN");
        v.extend_from_slice(&12u32.to_be_bytes());
        v.extend_from_slice(&chan);
        v.extend_from_slice(b"SSND");
        v.extend_from_slice(&8u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        let form_size = (v.len() - 8) as u32;
        v[4..8].copy_from_slice(&form_size.to_be_bytes());
        let mut d = AiffDemuxer::new();
        let mut ctx = AVFormatContext::new("t.aifc");
        let mut io = MemoryIo::from_slice(&v);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(st.codecpar.codec_tag, tag(b's', b'o', b'w', b't'));
        assert_eq!(st.codecpar.ch_layout.nb_channels, 6);
        assert_eq!(
            st.codecpar.ch_layout.mask,
            crate::aiff::layout_masks::FIVE_POINT_ONE
        );
        assert_eq!(st.codecpar.block_align, 12);
        assert!(st.metadata.is_empty());
        let md = ctx.metadata.as_ref().expect("format metadata");
        assert_eq!(md.count(), 1);
        assert_eq!(
            md.entries()[0].key,
            "title",
            "NAME metadata lives in AVFormatContext::metadata"
        );
        assert_eq!(md.entries()[0].value.as_deref(), Some("hello"));
    }

    #[test]
    fn invalid_rejected() {
        let mut d = AiffDemuxer::new();
        let mut ctx = AVFormatContext::new("bad");
        let mut io = MemoryIo::from_slice(b"FORM\0\0\0\x04AIFF");
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
    }
}
