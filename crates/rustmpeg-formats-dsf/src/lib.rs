//! DSF (DSD Stream File) demuxer — port of `libavformat/dsfdec.c`
//! (`dsf_probe`, `dsf_read_header`, `dsf_read_packet`, `read_id3`).
//!
//! Also hosts the DSS (Digital Speech Standard) demuxer from
//! `libavformat/dss.c` (see [`dss`]).
//!
//! Container layout: a 28-byte `DSD ` chunk (chunk size 28, file size,
//! ID3 pointer), a 52-byte `fmt ` chunk (version, format id, channel type,
//! channel count, DSD sample rate, bit order, sample count, block size,
//! reserved), then the `data` chunk.  `sample_rate` is the DSD bit rate
//! divided by 8 (bytes per channel), `block_align` is the per-channel
//! block size times the channel count, and packets are one interleaved
//! channel block each.
//!
//! Scope notes:
//! - ID3v2 tags at the ID3 pointer are parsed with the local `id3v2.c` port
//!   ([`id3v2`]): text frames land in `AVFormatContext.metadata`, APIC frames
//!   create attached-picture streams (`AVStream::attached_pic`) and CHAP
//!   frames create chapters, exactly like `ff_id3v2_read` /
//!   `ff_id3v2_parse_apic` / `ff_id3v2_parse_chapters`.  The upstream demuxer
//!   seeks back to offset 28 afterwards, so packets are unaffected.
//! - The last-packet path (data chunk larger than the audio described by
//!   `sample count`, i.e. padded final block and/or trailing tag bytes)
//!   follows the C per-channel read/skip loop literally.
//!
//! # Upstream audit (FFmpeg release/9.1)
//!
//! Every function of the ported C files was compared line by line with
//! release/9.1.  "ported" means the control flow, side effects and return
//! values match the C; deviations are listed under each table.
//!
//! ## `libavformat/dsfdec.c`
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | `dsf_probe` | [`probe_bytes`] | ported |
//! | `dsf_channel_layout[]` | [`DSF_CHANNEL_LAYOUT_MASKS`] | ported (masks; the UNSPEC entry has no mask in the local layout model) |
//! | `read_id3` | `read_id3` | ported; the `AVIO_SEEKABLE_NORMAL` guard is approximated by the failing seek |
//! | `dsf_read_header` | [`DsfDemuxer::read_header`] | ported |
//! | `dsf_read_packet` | [`DsfDemuxer::read_packet`] | ported |
//! | `ff_dsf_demuxer` | `impl InputFormat for DsfDemuxer` | ported; `AVFMT_GENERIC_INDEX`/`AVFMT_NO_BYTE_SEEK` are not modelled (there is no read seek) |
//!
//! Deviations:
//! - `pkt->dts` is set to `pts`.  `dsfdec.c` leaves `AV_NOPTS_VALUE`; the local
//!   model stores what the core's `compute_pkt_fields` would synthesize, and
//!   the oracle sidecars only carry `pts`.
//! - In the last-packet path a `packet_size` above `INT_MAX` is rejected with
//!   `AVERROR_INVALIDDATA`; C truncates the `int64_t` to the `int` parameter
//!   of `av_new_packet`/`avio_read`.
//!
//! ## `libavformat/iff.c` ([`iff`])
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | `get_metadata` | `IffDemuxer::get_metadata` | ported (av_dict_set errors are propagated; C ignores them) |
//! | `iff_probe` | `IffDemuxer::probe` | ported |
//! | `parse_dsd_diin` | `IffDemuxer::parse_dsd_diin` | ported |
//! | `parse_dsd_prop` | `IffDemuxer::parse_dsd_prop` | ported (CHNL sets mask+channels only) |
//! | `read_dst_frame` | `IffDemuxer::read_dst_frame` | ported |
//! | `new_stream` | `new_stream` | ported (allocation cannot fail in the local model) |
//! | `iff_read_header` | `IffDemuxer::read_header` | ported |
//! | `get_anim_duration` | `IffDemuxer::get_anim_duration` | ported (including the `size + size & 1` == 0 precedence quirk) |
//! | `get_sbdy_offset` | `IffDemuxer::get_sbdy_offset` | ported (same quirk) |
//! | `iff_read_packet` | `IffDemuxer::read_packet` | ported (`av_assert0(0)` returns `AVERROR_INVALIDDATA` because it is unreachable after header validation) |
//! | `ff_iff_demuxer` | `impl InputFormat for IffDemuxer` | ported; the demuxer flags are not modelled |
//!
//! The `av_log`/`avpriv_request_sample` side effects are not reproduced (the
//! error codes are).  `AVStream`/`AVChapter` metadata uses the local
//! `Vec<(String, String)>` dictionary, whose `av_dict_set` overwrite order
//! (swap-with-last, then append) matches `libavutil/dict.c`.
//!
//! ## Other modules
//!
//! [`dss`] ports every function of `libavformat/dss.c`; [`id3v2`] ports the
//! `libavformat/id3v2.c` functions the DSF/DSDIFF paths call: `ff_id3v2_match`,
//! `ff_id3v2_tag_len`, `id3v2_parse`, `read_ttag`, `read_lang_descr_tag`,
//! `read_geobtag`, `read_apic`, `read_priv`, `read_chapter`, `decode_str`,
//! `get_size`, `check_tag`, `merge_date`, `ff_metadata_conv`, `ff_id3v2_read`,
//! `ff_id3v2_parse_apic` and `ff_id3v2_parse_chapters` (compressed frames are
//! skipped because the workspace has no zlib port; see [`id3v2`]'s docs).

#![forbid(unsafe_code)]

pub mod dss;
pub mod id3v2;
pub mod iff;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::{AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

fn rl32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn rl64(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        d[o],
        d[o + 1],
        d[o + 2],
        d[o + 3],
        d[o + 4],
        d[o + 5],
        d[o + 6],
        d[o + 7],
    ])
}

fn read_up_to(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(off)
}

fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    if read_up_to(io, buf)? == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

fn read_rl32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(rl32(&b, 0))
}

fn read_rl64(io: &mut dyn AvioRead) -> Result<u64, i32> {
    let mut b = [0u8; 8];
    read_exact(io, &mut b)?;
    Ok(rl64(&b, 0))
}

/// `avio_skip`: seek forward when possible, else read and discard.
fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    if n <= 0 {
        return Ok(());
    }
    let pos = io.avio_tell();
    if io.avio_seek(pos.saturating_add(n), 0).is_ok() {
        return Ok(());
    }
    let mut left = n as u64;
    let mut buf = [0u8; 512];
    while left > 0 {
        let want = (left as usize).min(buf.len());
        let got = io.avio_read(&mut buf[..want])?;
        if got == 0 {
            return Err(AVERROR_EOF);
        }
        left -= got as u64;
    }
    Ok(())
}

/// `dsf_channel_layout[]` masks (avutil/channel_layout.h), indexed by the
/// DSF channel-type field: UNSPEC, MONO, STEREO, SURROUND, QUAD, 4POINT0,
/// 5POINT0_BACK, 5POINT1_BACK.
pub const DSF_CHANNEL_LAYOUT_MASKS: [u64; 8] = [0, 0x4, 0x3, 0x7, 0x33, 0x107, 0x37, 0x3F];

/// `dsf_probe`: `DSD ` magic and a 28-byte DSD chunk.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 12 || &data[0..4] != b"DSD " || rl64(data, 4) != 28 {
        return 0;
    }
    100
}

/// `read_id3`: seek to `id3pos`, parse every consecutive ID3v2 tag there
/// (`ff_id3v2_read` with `max_search_size == 0`), then create the attached
/// picture streams and chapters.  The caller seeks back to offset 28.
///
/// The C demuxer guards this with `pb->seekable & AVIO_SEEKABLE_NORMAL`; the
/// port's `AvioRead` has no seekable flag (the failing seek below has the
/// same effect for unseekable inputs).
fn read_id3(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, id3pos: u64) {
    if id3pos > i64::MAX as u64 || io.avio_seek(id3pos as i64, 0).is_err() {
        return;
    }
    let extra_meta = id3v2::id3v2_read(io, id3v2::ID3V2_DEFAULT_MAGIC, &mut ctx.metadata, 0);
    if !extra_meta.is_empty() {
        // dsfdec.c ignores the return values here too.
        let _ = id3v2::parse_apic(ctx, &extra_meta);
        let _ = id3v2::parse_chapters(ctx, &extra_meta);
    }
}

/// DSF demuxer state (`DSFContext`).
#[derive(Debug, Default)]
pub struct DsfDemuxer {
    data_end: u64,
    audio_size: u64,
    data_size: u64,
    data_offset: i64,
    started: bool,
}

impl DsfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DsfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dsf"
    }

    fn long_name(&self) -> &'static str {
        "DSD Stream File (DSF)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let _ = skip(io, 4); // "DSD " (probe already matched it)
        if read_rl64(io)? != 28 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Primary stream is created before any ID3 cover-art streams.
        ctx.new_stream();

        let _ = skip(io, 8); // file size
        let id3pos = read_rl64(io)?;
        read_id3(ctx, io, id3pos);
        let _ = io.avio_seek(28, 0);

        // fmt chunk
        if read_rl32(io)? != u32::from_le_bytes(*b"fmt ") || read_rl64(io)? != 52 {
            return Err(AVERROR_INVALIDDATA);
        }
        if read_rl32(io)? != 1 {
            return Err(AVERROR_INVALIDDATA); // unknown format version
        }
        if read_rl32(io)? != 0 {
            return Err(AVERROR_INVALIDDATA); // unknown format id
        }
        let channel_type = read_rl32(io)?;
        let st = &mut ctx.streams[0];
        if (channel_type as usize) < DSF_CHANNEL_LAYOUT_MASKS.len() {
            let mask = DSF_CHANNEL_LAYOUT_MASKS[channel_type as usize];
            st.codecpar.ch_layout.mask = mask;
            st.codecpar.ch_layout.nb_channels = mask.count_ones() as i32;
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let channels = read_rl32(io)? as i32;
        if st.codecpar.ch_layout.nb_channels == 0 {
            st.codecpar.ch_layout.nb_channels = channels;
        } else if channels != st.codecpar.ch_layout.nb_channels {
            return Err(-22); // AVERROR(EINVAL): channel count mismatch
        }
        let sample_rate = (read_rl32(io)? / 8) as i32;
        st.codecpar.sample_rate = sample_rate;
        if st.codecpar.ch_layout.nb_channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        match read_rl32(io)? {
            1 => st.codecpar.codec_id = AV_CODEC_ID_DSD_LSBF_PLANAR,
            8 => st.codecpar.codec_id = AV_CODEC_ID_DSD_MSBF_PLANAR,
            _ => return Err(AVERROR_INVALIDDATA), // unknown most significant bit
        }
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_DSD;

        let channels = st.codecpar.ch_layout.nb_channels;
        self.audio_size = read_rl64(io)?
            .wrapping_div(8)
            .wrapping_mul(channels as u64);
        let block_align = read_rl32(io)? as i32;
        if block_align <= 0 || block_align > i32::MAX / channels {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = block_align * channels;
        st.codecpar.bit_rate = i64::from(channels) * 8 * i64::from(sample_rate);
        // avpriv_set_pts_info(st, 64, 1, sample_rate): av_reduce()s the time
        // base (den 0 is rejected) and sets pts_wrap_bits = 64.
        avpriv_set_pts_info(st, 64, 1, sample_rate as u32);
        let _ = skip(io, 4); // reserved

        // data chunk
        self.data_end = io.avio_tell() as u64;
        if read_rl32(io)? != u32::from_le_bytes(*b"data") {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data_size = read_rl64(io)?.wrapping_sub(12);
        self.data_end = self
            .data_end
            .wrapping_add(self.data_size)
            .wrapping_add(12);
        self.data_offset = io.avio_tell();
        self.started = true;
        ctx.format_name = "dsf".to_string();
        ctx.format_long_name = "DSD Stream File (DSF)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        let pos = io.avio_tell();
        let channels = ctx.streams[0].codecpar.ch_layout.nb_channels;
        let block_align = ctx.streams[0].codecpar.block_align;
        if pos as u64 >= self.data_end {
            return Err(AVERROR_EOF);
        }

        if self.data_size > self.audio_size
            && pos as u64 == self.data_end.wrapping_sub(block_align as u64)
        {
            let data_pos = pos - self.data_offset;
            let packet_size =
                self.audio_size.wrapping_sub(data_pos as u64) as i64;
            let skip_size = self
                .data_size
                .wrapping_sub(data_pos as u64)
                .wrapping_sub(packet_size as u64);
            if packet_size <= 0 || skip_size <= 0 || packet_size > i64::from(i32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut data = vec![0u8; packet_size as usize];
            let per_ch = packet_size / i64::from(channels);
            let skip_ch = skip_size / channels as u64;
            let mut dst = 0usize;
            for _ in 0..channels {
                let n = read_up_to(io, &mut data[dst..dst + per_ch as usize])?;
                if (n as i64) < per_ch {
                    return Err(AVERROR_EOF);
                }
                dst += n;
                let _ = skip(io, skip_ch as i64);
            }
            let mut pkt = AVPacket::new(&data);
            pkt.pos = pos;
            pkt.stream_index = 0;
            pkt.pts = (pos - self.data_offset) / i64::from(channels);
            pkt.dts = pkt.pts;
            pkt.duration = packet_size / i64::from(channels);
            if let Some(st) = ctx.streams.first() {
                pkt.time_base = st.time_base;
            }
            return Ok(pkt);
        }

        // av_get_packet(pb, pkt, FFMIN(data_end - pos, block_align)).
        let size = (self.data_end.wrapping_sub(pos as u64)).min(block_align as u64) as usize;
        let mut data = vec![0u8; size];
        let n = read_up_to(io, &mut data)?;
        if n == 0 {
            // av_get_packet() unrefs the packet and returns 0; the core drops
            // the empty packet and the next avio_read hits EOF. Returning EOF
            // here is the observable equivalent (and never loops).
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        // append_packet_chunked(): a short read marks the packet corrupt.
        if n < size {
            pkt.flags |= rustmpeg_util::pkt_flag::CORRUPT;
        }
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.pts = (pos - self.data_offset) / i64::from(channels);
        pkt.dts = pkt.pts;
        pkt.duration = i64::from(block_align) / i64::from(channels);
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_requires_magic_and_chunk_size() {
        let mut d = vec![0u8; 12];
        d[0..4].copy_from_slice(b"DSD ");
        d[4..12].copy_from_slice(&28u64.to_le_bytes());
        assert_eq!(probe_bytes(&d), 100);
        d[4..12].copy_from_slice(&29u64.to_le_bytes());
        assert_eq!(probe_bytes(&d), 0);
        let mut bad = vec![0u8; 12];
        bad[0..4].copy_from_slice(b"DSF ");
        bad[4..12].copy_from_slice(&28u64.to_le_bytes());
        assert_eq!(probe_bytes(&bad), 0);
        assert_eq!(probe_bytes(b"DSD "), 0);
    }

    #[test]
    fn channel_layout_table_matches_avutil() {
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[1].count_ones(), 1); // mono
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[2].count_ones(), 2); // stereo
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[3].count_ones(), 3); // surround
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[4].count_ones(), 4); // quad
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[5].count_ones(), 4); // 4.0
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[6].count_ones(), 5); // 5.0 back
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[7].count_ones(), 6); // 5.1 back
    }
}
