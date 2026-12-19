//! `libavformat/s337m.c` -- SMPTE 337M (Dolby E) demuxer, plus the
//! `libavformat/spdif.c` byte-swap helper it calls (FFmpeg release/9.1).
//!
//! Ported literally:
//! - the marker constants and `IS_16LE_MARKER`/`IS_20LE_MARKER`/
//!   `IS_24LE_MARKER`/`IS_LE_MARKER` as [`is_16le_marker`],
//!   [`is_20le_marker`], [`is_24le_marker`], [`is_le_marker`]
//! - `s337m_get_offset_and_codec` as [`s337m_get_offset_and_codec`]
//! - `s337m_probe` as [`s337m_probe`]
//! - `bswap_buf24` as [`bswap_buf24`]
//! - `ff_spdif_bswap_buf16` (spdif.c) as [`ff_spdif_bswap_buf16`]
//! - `s337m_read_header` / `s337m_read_packet` as [`S337mDemuxer`]
//!
//! # Rust model
//!
//! * The probe reads up to six bytes past the end of the probe buffer in C;
//!   that is legal there because `AVProbeData.buf` is padded with zeroes.
//!   The port models the padding with [`read_padded`].
//! * `ff_spdif_bswap_buf16(dst, src, w)` is ported in place: every in-tree
//!   caller passes `dst == src`, and Rust slices cannot alias. `w` is the C
//!   element count.
//! * `av_get_packet()` is modelled inside [`s337m_read_packet`]: the packet
//!   payload is read until `offset` bytes or EOF; the C `pkt->pos` is set
//!   from `avio_tell()`.
//!
//! # Documented skips
//!
//! * `avpriv_report_missing_feature()` log messages (no log context).
//! * `ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS`: the local
//!   [`AVStream`](crate::context::AVStream) has no `FFStream` fields;
//!   [`crate::demux::DemuxStream::need_parsing`] carries that state.
//! * `s->ctx_flags |= AVFMTCTX_NOHEADER`: the local `AVFormatContext` has no
//!   `ctx_flags`; [`crate::demux::DemuxContext::ctx_flags`] carries it.

use crate::avio::AvioRead;
use crate::context::{AVFormatContext, InputFormat};
use crate::format::{AVPROBE_SCORE_EXTENSION, media_type};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DOLBY_E;
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_PATCHWELCOME};

/// `MARKER_16LE`.
pub const MARKER_16LE: u64 = 0x72F8_1F4E;
/// `MARKER_20LE`.
pub const MARKER_20LE: u64 = 0x2087_6FF0_E154;
/// `MARKER_24LE`.
pub const MARKER_24LE: u64 = 0x72F8_961F_4EA5;

/// `IS_16LE_MARKER()`.
#[must_use]
pub const fn is_16le_marker(state: u64) -> bool {
    (state & 0xFFFF_FFFF) == MARKER_16LE
}

/// `IS_20LE_MARKER()`.
#[must_use]
pub const fn is_20le_marker(state: u64) -> bool {
    (state & 0xF0FF_FFF0_FFFF) == MARKER_20LE
}

/// `IS_24LE_MARKER()`.
#[must_use]
pub const fn is_24le_marker(state: u64) -> bool {
    (state & 0xFFFF_FFFF_FFFF) == MARKER_24LE
}

/// `IS_LE_MARKER()`.
#[must_use]
pub const fn is_le_marker(state: u64) -> bool {
    is_16le_marker(state) || is_20le_marker(state) || is_24le_marker(state)
}

/// `s337m_get_offset_and_codec()`: validate the SMPTE 337M burst header and
/// derive the Dolby E frame offset. `codec` is the C `enum AVCodecID *`.
pub fn s337m_get_offset_and_codec(
    state: u64,
    mut data_type: i32,
    mut data_size: i32,
    offset: &mut i32,
    codec: Option<&mut i32>,
) -> i32 {
    let word_bits;
    if is_16le_marker(state) {
        word_bits = 16;
    } else if is_20le_marker(state) {
        data_type >>= 8;
        data_size >>= 4;
        word_bits = 20;
    } else {
        data_type >>= 8;
        word_bits = 24;
    }

    if (data_type & 0x1F) != 0x1C {
        return AVERROR_PATCHWELCOME;
    }

    if let Some(codec) = codec {
        *codec = AV_CODEC_ID_DOLBY_E;
    }

    // C switch on `data_size / word_bits` (truncating integer division).
    *offset = match data_size / word_bits {
        3648 => 1920,
        3644 => 2002,
        3640 => 2000,
        3040 => 1601,
        _ => return AVERROR_PATCHWELCOME,
    };

    *offset -= 4;
    *offset *= ((word_bits + 7) >> 3) * 2;
    0
}

/// Padded probe-buffer read (`AV_RLxx` on a buffer with zero padding).
fn read_padded(buf: &[u8], pos: usize) -> u8 {
    buf.get(pos).copied().unwrap_or(0)
}

/// `AV_RL16()` over a zero-padded buffer.
fn rl16_padded(buf: &[u8], pos: usize) -> u32 {
    u32::from(read_padded(buf, pos)) | (u32::from(read_padded(buf, pos + 1)) << 8)
}

/// `AV_RL24()` over a zero-padded buffer.
fn rl24_padded(buf: &[u8], pos: usize) -> u32 {
    u32::from(read_padded(buf, pos))
        | (u32::from(read_padded(buf, pos + 1)) << 8)
        | (u32::from(read_padded(buf, pos + 2)) << 16)
}

/// `s337m_probe()`: count valid Dolby E burst markers; a dominant marker type
/// (more than 3 and more than 3/4 of all markers) scores
/// `AVPROBE_SCORE_EXTENSION + 1`.
#[must_use]
pub fn s337m_probe(buf: &[u8]) -> i32 {
    let mut state: u64 = 0;
    let mut markers = [0i32; 3];
    let mut pos: i64 = 0;

    while pos < buf.len() as i64 {
        state = (state << 8) | u64::from(buf[pos as usize]);
        if !is_le_marker(state) {
            pos += 1;
            continue;
        }

        let base = (pos + 1) as usize;
        let (data_type, data_size) = if is_16le_marker(state) {
            (rl16_padded(buf, base) as i32, rl16_padded(buf, base + 2) as i32)
        } else {
            (rl24_padded(buf, base) as i32, rl24_padded(buf, base + 3) as i32)
        };

        let mut offset = 0i32;
        if s337m_get_offset_and_codec(state, data_type, data_size, &mut offset, None) != 0 {
            pos += 1;
            continue;
        }

        let i = if is_16le_marker(state) {
            0
        } else if is_20le_marker(state) {
            1
        } else {
            2
        };
        markers[i] += 1;

        pos += if is_16le_marker(state) { 4 } else { 6 };
        pos += i64::from(offset);
        state = 0;
        pos += 1; // the C for-loop increment
    }

    let mut sum = 0;
    let mut max = 0;
    for i in 0..markers.len() {
        sum += markers[i];
        if markers[max] < markers[i] {
            max = i;
        }
    }

    if markers[max] > 3 && markers[max] * 4 > sum * 3 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `bswap_buf24()`: reverse each 3-byte group (in place).
pub fn bswap_buf24(data: &mut [u8]) {
    let mut i = 0;
    while i + 3 <= data.len() {
        data.swap(i, i + 2);
        i += 3;
    }
}

/// `ff_spdif_bswap_buf16()` (spdif.c): byte-swap `w` 16-bit words in place.
/// The C signature is `(uint16_t *dst, const uint16_t *src, int w)` and every
/// in-tree caller passes the same buffer for `dst` and `src`; Rust cannot
/// alias slices, so the buffer is swapped in place.
///
/// `w` must not exceed `buf.len()` (the C code has no bound either).
pub fn ff_spdif_bswap_buf16(buf: &mut [u16], w: usize) {
    let mut i = 0;
    while i + 8 <= w {
        for j in 0..8 {
            buf[i + j] = buf[i + j].swap_bytes();
        }
        i += 8;
    }
    while i < w {
        buf[i] = buf[i].swap_bytes();
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// AVIO helpers (AvioRead view)
// ---------------------------------------------------------------------------

/// `avio_r8()`: one byte, `AVERROR_EOF` at end of file or on a read error.
fn avio_r8(io: &mut dyn AvioRead) -> i32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => i32::from(b[0]),
        _ => AVERROR_EOF,
    }
}

/// `avio_rl16()`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let mut val = avio_r8(io) as u32;
    val |= (avio_r8(io) as u32) << 8;
    val
}

/// `avio_rl24()`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let mut val = avio_r8(io) as u32;
    val |= (avio_r8(io) as u32) << 8;
    val |= (avio_r8(io) as u32) << 16;
    val
}

/// `av_get_packet()` without the refcounting details: read up to `size`
/// bytes into `pkt`, return the byte count (short at EOF) or a negative
/// error. `pkt->pos` is the position before the payload.
fn av_get_packet(io: &mut dyn AvioRead, pkt: &mut AVPacket, size: i32) -> i32 {
    let pos = io.avio_tell();
    let want = size.max(0) as usize;
    let mut data = vec![0u8; want];
    let mut n = 0usize;
    let mut err = 0i32;
    while n < want {
        match io.avio_read(&mut data[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) => {
                err = e;
                break;
            }
        }
    }
    if n == 0 {
        // av_packet_unref() on a failed/empty read.
        *pkt = AVPacket::default();
        return if err != 0 { err } else { AVERROR_EOF };
    }
    // avio_read() reports a partial read as its length even when the last
    // protocol call failed, so a positive `n` wins over `err`.
    *pkt = AVPacket::new(&data[..n]);
    pkt.pos = pos;
    n as i32
}

/// `s337m_read_packet()`: find the next burst marker, parse its header, read
/// the Dolby E frame and byte-swap it into little-endian PCM words. Creates
/// stream 0 on the first packet.
pub fn s337m_read_packet(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    pkt: &mut AVPacket,
) -> i32 {
    let mut state: u64 = 0;

    loop {
        let b = avio_r8(io);
        // C: state = (state << 8) | avio_r8(pb) with uint64_t state, so an
        // EOF int (-1) sign-extends.
        state = (state << 8) | (i64::from(b) as u64);
        if b == AVERROR_EOF {
            return AVERROR_EOF;
        }
        if is_le_marker(state) {
            break;
        }
    }

    let (data_type, data_size) = if is_16le_marker(state) {
        (avio_rl16(io) as i32, avio_rl16(io) as i32)
    } else {
        (avio_rl24(io) as i32, avio_rl24(io) as i32)
    };

    let mut offset = 0i32;
    let mut codec = 0i32;
    let ret = s337m_get_offset_and_codec(
        state,
        data_type,
        data_size,
        &mut offset,
        Some(&mut codec),
    );
    if ret < 0 {
        return ret;
    }

    let ret = av_get_packet(io, pkt, offset);
    if ret != offset {
        return if ret < 0 { ret } else { AVERROR_EOF };
    }

    if is_16le_marker(state) {
        let w = pkt.size() >> 1;
        // The payload is a byte buffer; reinterpret as native u16 words the
        // way the C cast does (unaligned access is avoided by chunks).
        let mut words = Vec::with_capacity(w);
        for c in pkt.data().chunks_exact(2) {
            words.push(u16::from_ne_bytes([c[0], c[1]]));
        }
        ff_spdif_bswap_buf16(&mut words, w);
        let out = pkt.make_writable();
        for (i, word) in words.iter().enumerate() {
            out[2 * i..2 * i + 2].copy_from_slice(&word.to_ne_bytes());
        }
    } else {
        bswap_buf24(pkt.make_writable());
    }

    if ctx.streams.is_empty() {
        let st = ctx.new_stream();
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.codec_id = codec;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS: skipped (see
        // the module docs).
    }

    0
}

/// The `s337m` demuxer (`ff_s337m_demuxer`).
#[derive(Debug, Default, Clone, Copy)]
pub struct S337mDemuxer;

impl InputFormat for S337mDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        s337m_probe(data)
    }

    fn name(&self) -> &'static str {
        "s337m"
    }

    fn long_name(&self) -> &'static str {
        "SMPTE 337M"
    }

    fn read_header(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // s->ctx_flags |= AVFMTCTX_NOHEADER: skipped (see the module docs).
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = AVPacket::default();
        let ret = s337m_read_packet(ctx, io, &mut pkt);
        if ret < 0 { Err(ret) } else { Ok(pkt) }
    }
}
