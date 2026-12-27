//! APNG muxer — literal port of `libavformat/apngenc.c` (`ff_apng_muxer`),
//! `FFmpeg` release/9.1.
//!
//! The muxer wraps already-encoded APNG packets (codec `AV_CODEC_ID_APNG`).
//! It is a thin chunk-level layer:
//!
//! * `write_header` writes the 8-byte PNG signature ([`PNGSIG`]) and stashes
//!   `streams[0]->codecpar.extradata` (the PNG header chunks produced by the
//!   encoder: IHDR, pHYs, ...).
//! * `write_packet` buffers one packet (`prev_packet`) and, on the next
//!   packet, flushes the previous one through [`Self::flush_packet`].
//! * `flush_packet` writes the previous packet's bytes, rewriting the fcTL
//!   delay when the encoder left it 0/0 (the APNG encoder always does;
//!   `pngenc.c`: "delay filled in during muxing"). The delay comes from
//!   `(packet->dts - prev_packet->dts) * stream_time_base.num / den` reduced
//!   with [`av_reduce`] to 16 bits, or — for the final packet — from the
//!   `final_delay` option, or — when that is 0 — from the previous frame's
//!   delay. Before the first frame it writes the animation control (acTL)
//!   chunk with a placeholder frame count, and it honours
//!   `AV_PKT_DATA_NEW_EXTRADATA` side data on the buffered packet (this is
//!   how the APNG encoder delivers its PNG headers: the stream extradata is
//!   empty and the first emitted packet carries IHDR/pHYs as side data).
//! * `write_trailer` flushes the last packet, writes IEND and — on a
//!   seekable sink — patches the acTL frame count/plays.
//!
//! Output layout (animated case):
//!
//! ```text
//! PNGSIG (8)
//! [extradata: IHDR, pHYs, ...]
//! acTL (num_frames placeholder 0xFFFFFFFF, plays)   <- only when extradata
//!                                                      has no acTL chunk
//! per frame: fcTL (delay rewritten when 0/0) + IDAT/fdAT/... chunks
//! IEND
//! ```
//!
//! A single-frame input produces a plain PNG: the acTL chunk (if present in
//! extradata) and the packet's fcTL chunk are stripped and no acTL is added.
//!
//! # Seekable trailer
//!
//! `AvioWrite` is write-only, so the acTL patch lives in
//! [`ApngMuxer::write_trailer_seekable`] (same pattern as the RSO/SoX/ADX
//! muxers) and [`ApngMuxer::patch_actl`] for callers owning the finished
//! buffer. [`OutputFormat::write_trailer`] performs the non-seekable subset
//! (flush + IEND), exactly like upstream does when
//! `io_context->seekable & AVIO_SEEKABLE_NORMAL` is clear.
//!
//! # Port limits (vs the C original)
//!
//! * The C code dereferences `format_context->streams[0]` without checking;
//!   the port returns `AVERROR(EINVAL)` for an empty stream list.
//! * `av_mallocz`/`av_packet_alloc` failures (`AVERROR(ENOMEM)`) cannot happen
//!   with Rust `Vec`/`Arc`; the allocation-failure paths are not modelled.
//! * `av_log` is called with a `None` context (the crate's
//!   `AVFormatContext` does not implement `OptObject`); the message text and
//!   levels match upstream.
//! * `AVOption` range validation (`plays`/`final_delay` in 0..=65535) belongs
//!   to the option layer and is not repeated here; the fields are public so
//!   callers can set them like `av_opt_set` on the C `priv_data`.
//! * `apng_find_chunk` returns `None` instead of reading out of bounds when
//!   the buffer is truncated (upstream's `AV_RB32(buf + b)` is UB there).
//! * After the final flush `prev_packet` is cleared (`None`); upstream keeps
//!   an allocated-but-unref'd packet, so calling `write_packet` after
//!   `write_trailer` is invalid usage in both (UB upstream, restart here).
//! * `AV_INPUT_BUFFER_PADDING_SIZE` zero padding of `extra_data` is not
//!   modelled: only the logical bytes are ever read or written.

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::intreadwrite::{av_rb16, av_rb32, av_wb16, av_wb32};
use rustmpeg_util::log::{av_log, AV_LOG_INFO, AV_LOG_WARNING};
use rustmpeg_util::{
    av_crc, av_crc_get_table, av_reduce, AvCrcId, AVPacket, AVRational, AVERROR_BUG,
    AVERROR_INVALIDDATA, AV_PKT_DATA_NEW_EXTRADATA,
};

use crate::muxio::{AvioWriteSeek, wb32, wb64};

/// `AVERROR(EINVAL)` (rustmpeg-util does not re-export the errno tag).
const AVERROR_EINVAL: i32 = -22;

/// `AVERROR(EIO)` for a short write.
const AVERROR_EIO: i32 = -5;

/// `PNGSIG` (libavcodec/png.h): PNG file signature as a big-endian word.
pub const PNGSIG: u64 = 0x8950_4e47_0d0a_1a0a;

/// `APNG_FCTL_CHUNK_SIZE` (libavcodec/apng.h): fcTL payload length,
/// excluding length/fourcc/CRC.
pub const APNG_FCTL_CHUNK_SIZE: usize = 26;

/// `MKBETAG('a', 'c', 'T', 'L')`.
pub const AC_TL: u32 = mkbetag(b'a', b'c', b'T', b'L');
/// `MKBETAG('f', 'c', 'T', 'L')`.
pub const FC_TL: u32 = mkbetag(b'f', b'c', b'T', b'L');
/// `MKBETAG('I', 'E', 'N', 'D')`.
pub const I_END: u32 = mkbetag(b'I', b'E', b'N', b'D');

/// `MKBETAG(a, b, c, d)` (libavformat/internal.h): big-endian fourcc.
const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (d as u32) | ((c as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

/// `avio_write` + short-write check (`avio_write` returns the bytes written).
fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(AVERROR_EIO)
    }
}

/// `apng_find_chunk`: offset of the first chunk with fourcc `tag` in `buf`.
///
/// Walks the chunk chain (`length + 12` per chunk) exactly like the C loop
/// `for (b = 0; AV_RB32(buf + b) + 12ULL <= length - b; b += ...)`. Returns
/// `None` when the chain ends or a chunk would overrun the buffer (upstream
/// reads `AV_RB32(buf + b)` before the bounds check — UB on truncated input).
#[must_use]
pub fn apng_find_chunk(tag: u32, buf: &[u8]) -> Option<usize> {
    let length = buf.len();
    let mut b: usize = 0;
    loop {
        // C reads AV_RB32(buf + b) here; guard the load first.
        if b + 4 > length {
            break;
        }
        let chunk_len = u64::from(av_rb32(&buf[b..]));
        if chunk_len + 12 > (length - b) as u64 {
            break;
        }
        if av_rb32(&buf[b + 4..]) == tag {
            return Some(b);
        }
        // The guard above bounds chunk_len by length, so the u64 -> usize
        // truncation is infallible (C: size_t b += AV_RB32(...) + 12ULL).
        #[allow(clippy::cast_possible_truncation)]
        let step = chunk_len as usize;
        b += step + 12;
    }
    None
}

/// `apng_write_chunk`: `length` (big-endian u32) + fourcc + payload + CRC-32.
///
/// The CRC uses the `AV_CRC_32_IEEE_LE` table over fourcc + payload,
/// initialised to `~0U` and final-XORed with `~0U` (PNG's CRC-32).
///
/// # Errors
/// Propagates short writes from the sink; `AVERROR(BUG)` if the CRC table is
/// unavailable (a compile-time constant, so unreachable).
pub fn apng_write_chunk(io: &mut dyn AvioWrite, tag: u32, buf: &[u8]) -> Result<(), i32> {
    // av_assert0(crc_table) — the standard table is a compile-time constant.
    let crc_table = av_crc_get_table(AvCrcId::Crc32IeeeLe).ok_or(AVERROR_BUG)?;
    let mut crc: u32 = !0;
    let length = buf.len();
    // avio_wb32(io_context, length): C truncates size_t to unsigned int.
    #[allow(clippy::cast_possible_truncation)]
    let length = length as u32;
    wb32(io, length)?;
    let mut tagbuf = [0u8; 4];
    av_wb32(&mut tagbuf, tag);
    crc = av_crc(crc_table, crc, &tagbuf);
    wb32(io, tag)?;
    if !buf.is_empty() {
        crc = av_crc(crc_table, crc, buf);
        write_all(io, buf)?;
    }
    wb32(io, !crc)?;
    Ok(())
}

/// `APNGMuxContext` + `ff_apng_muxer`.
///
/// The two `AVOption`s are public fields so callers can set them exactly like
/// `av_opt_set` on the C `priv_data` (option-layer range checks are not
/// repeated):
///
/// * `plays` — `"plays"` (`AV_OPT_TYPE_INT`, default 1, range 0..=65535):
///   0 = infinite loop, 1 = no loop.
/// * `last_delay` — `"final_delay"` (`AV_OPT_TYPE_RATIONAL`, default 0/1,
///   num/den range 0..=65535): forced delay after the last frame.
#[derive(Debug)]
pub struct ApngMuxer {
    /// `uint32_t plays` ("plays", default 1).
    pub plays: u32,
    /// `AVRational last_delay` (`"final_delay"`, default 0/1).
    pub last_delay: AVRational,
    /// `uint64_t acTL_offset` (0 = no acTL written by this muxer).
    ac_tl_offset: u64,
    /// `uint32_t frame_number`.
    frame_number: u32,
    /// `AVPacket *prev_packet` (`None` = C NULL, not allocated yet).
    prev_packet: Option<AVPacket>,
    /// `AVRational prev_delay` (zeroed `priv_data` default `{0, 0}`).
    prev_delay: AVRational,
    /// `int framerate_warned`.
    framerate_warned: bool,
    /// `uint8_t *extra_data` + `int extra_data_size`.
    extra_data: Vec<u8>,
    extra_data_size: i32,
}

impl ApngMuxer {
    /// `ff_apng_muxer` with the `AVOption` defaults applied
    /// (`plays = 1`, `final_delay = av_d2q(0) = 0/1`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            plays: 1,
            last_delay: AVRational::new(0, 1),
            ac_tl_offset: 0,
            frame_number: 0,
            prev_packet: None,
            prev_delay: AVRational::new(0, 0),
            framerate_warned: false,
            extra_data: Vec::new(),
            extra_data_size: 0,
        }
    }

    /// `flush_packet(format_context, NULL)` + IEND: the trailer body shared
    /// by the seekable and non-seekable paths.
    fn flush_and_iend(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.prev_packet.is_some() {
            self.flush_packet(ctx, io, None)?;
        }
        apng_write_chunk(io, I_END, &[])
    }

    /// `apng_write_trailer` with a seekable sink (`AvioWriteSeek` models
    /// `AVIO_SEEKABLE_NORMAL`): flushes the last packet, writes IEND, then
    /// seeks back to `acTL_offset` and rewrites the acTL chunk with the final
    /// frame count and plays. The sink position is left at
    /// `acTL_offset + 20`, exactly like upstream (no seek back to the end).
    ///
    /// # Errors
    /// Propagates flush/write/seek errors from the sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        self.flush_and_iend(ctx, io)?;
        if self.ac_tl_offset != 0 {
            // C: avio_seek(io_context, apng->acTL_offset, SEEK_SET) —
            // uint64_t passed to an int64_t parameter.
            #[allow(clippy::cast_possible_wrap)]
            let offset = self.ac_tl_offset as i64;
            io.avio_seek(offset, 0)?;
            let mut buf = [0u8; 8];
            av_wb32(&mut buf[..4], self.frame_number);
            av_wb32(&mut buf[4..], self.plays);
            apng_write_chunk(io, AC_TL, &buf)?;
        }
        Ok(())
    }

    /// Patch the acTL chunk of a finished buffer (same bytes as the
    /// seekable trailer patch, for callers that own the output).
    ///
    /// # Errors
    /// Returns `AVERROR(EINVAL)` when `acTL_offset` is out of range.
    pub fn patch_actl(&self, buf: &mut [u8]) -> Result<(), i32> {
        if self.ac_tl_offset == 0 {
            return Ok(());
        }
        let off = usize::try_from(self.ac_tl_offset).map_err(|_| AVERROR_EINVAL)?;
        // acTL chunk: length(4) + "acTL"(4) + num_frames(4) + plays(4) + crc(4)
        if off + 20 > buf.len() {
            return Err(AVERROR_EINVAL);
        }
        let mut data = [0u8; 8];
        av_wb32(&mut data[..4], self.frame_number);
        av_wb32(&mut data[4..], self.plays);
        buf[off + 8..off + 16].copy_from_slice(&data);
        let crc_table = av_crc_get_table(AvCrcId::Crc32IeeeLe).ok_or(AVERROR_BUG)?;
        let mut tagbuf = [0u8; 4];
        av_wb32(&mut tagbuf, AC_TL);
        let mut crc = av_crc(crc_table, !0, &tagbuf);
        crc = av_crc(crc_table, crc, &data);
        buf[off + 16..off + 20].copy_from_slice(&(!crc).to_be_bytes());
        Ok(())
    }

    /// `flush_packet`: write the buffered `prev_packet`, then replace it with
    /// `packet` (or clear it when `packet` is `None`, the trailer call).
    #[allow(clippy::too_many_lines)] // mirrors the upstream flush_packet
    fn flush_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        packet: Option<&AVPacket>,
    ) -> Result<(), i32> {
        // av_assert0(apng->prev_packet)
        let Some(prev) = self.prev_packet.clone() else {
            return Err(AVERROR_BUG);
        };
        // C: format_context->streams[0] (unchecked upstream).
        let time_base = ctx
            .streams
            .first()
            .ok_or(AVERROR_EINVAL)?
            .time_base;

        // side_data = av_packet_get_side_data(apng->prev_packet,
        //     AV_PKT_DATA_NEW_EXTRADATA, &side_data_size);
        // (av_packet_get_side_data sets *size = 0 when the type is absent.)
        let side_data = prev
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
            .map(|(_, v)| v.as_slice());

        if let Some(sd) = side_data {
            if !sd.is_empty() {
                if sd.len() > i32::MAX as usize {
                    return Err(AVERROR_EINVAL);
                }
                // av_freep(&extra_data); av_mallocz(size + padding); memcpy.
                self.extra_data = sd.to_vec();
                // Guarded by the INT_MAX check above (C: int extra_data_size).
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let size = sd.len() as i32;
                self.extra_data_size = size;
            }
        }

        if self.frame_number == 0 && packet.is_none() {
            av_log(
                None,
                AV_LOG_INFO,
                "Only a single frame so saving as a normal PNG.\n",
            );

            // Write normal PNG headers without acTL chunk
            match apng_find_chunk(AC_TL, &self.extra_data) {
                Some(existing_actl_chunk) => {
                    let chunk_after_actl = existing_actl_chunk
                        + av_rb32(&self.extra_data[existing_actl_chunk..]) as usize
                        + 12;
                    io.avio_write(&self.extra_data[..existing_actl_chunk])?;
                    io.avio_write(&self.extra_data[chunk_after_actl..])?;
                }
                None => {
                    io.avio_write(&self.extra_data)?;
                }
            }

            // Write frame data without fcTL chunk
            let data = prev.data();
            match apng_find_chunk(FC_TL, data) {
                Some(existing_fctl_chunk) => {
                    let chunk_after_fctl = existing_fctl_chunk
                        + av_rb32(&data[existing_fctl_chunk..]) as usize
                        + 12;
                    io.avio_write(&data[..existing_fctl_chunk])?;
                    io.avio_write(&data[chunk_after_fctl..])?;
                }
                None => {
                    io.avio_write(data)?;
                }
            }
        } else {
            let data = prev.data();
            let data_end = data.len();

            if self.frame_number == 0 {
                // Write normal PNG headers
                io.avio_write(&self.extra_data)?;

                if apng_find_chunk(AC_TL, &self.extra_data).is_none() {
                    // Write animation control header
                    // C: uint64_t acTL_offset = avio_tell(pb) (int64_t).
                    #[allow(clippy::cast_sign_loss)]
                    let tell = io.avio_tell() as u64;
                    self.ac_tl_offset = tell;
                    let mut buf = [0u8; 8];
                    // number of frames (filled in later)
                    av_wb32(&mut buf[..4], u32::MAX);
                    av_wb32(&mut buf[4..], self.plays);
                    apng_write_chunk(io, AC_TL, &buf)?;
                }
            }

            let existing_fctl_chunk = apng_find_chunk(FC_TL, data);
            let mut write_from = 0usize;
            if let Some(fctl_off) = existing_fctl_chunk {
                #[allow(clippy::cast_possible_truncation)] // const 26
                let fctl_size = APNG_FCTL_CHUNK_SIZE as u32;
                if av_rb32(&data[fctl_off..]) != fctl_size {
                    return Err(AVERROR_INVALIDDATA);
                }

                // existing_fctl_chunk += 8: chunk payload start
                let fctl = fctl_off + 8;
                let mut delay = AVRational {
                    num: i32::from(av_rb16(&data[fctl + 20..])),
                    den: i32::from(av_rb16(&data[fctl + 22..])),
                };

                if delay.num == 0 && delay.den == 0 {
                    let mut new_fctl_chunk = [0u8; APNG_FCTL_CHUNK_SIZE];

                    if let Some(pkt) = packet {
                        // int64_t delay_num_raw = (packet->dts - prev_packet->dts)
                        //     * codec_stream->time_base.num;
                        // (C signed overflow is UB; wrapping matches the
                        // hardware result.)
                        let delay_num_raw =
                            (pkt.dts - prev.dts).wrapping_mul(i64::from(time_base.num));
                        let delay_den_raw = i64::from(time_base.den);
                        let (num, den, exact) =
                            av_reduce(delay_num_raw, delay_den_raw, i64::from(u16::MAX));
                        delay = AVRational::new(num, den);
                        if exact == 0 && !self.framerate_warned {
                            av_log(
                                None,
                                AV_LOG_WARNING,
                                "Frame rate is too high or specified too precisely. Unable to copy losslessly.\n",
                            );
                            self.framerate_warned = true;
                        }
                    } else if self.last_delay.num > 0 {
                        delay = self.last_delay;
                    } else {
                        delay = self.prev_delay;
                    }

                    // avio_write(io_context, data, (existing_fctl_chunk - 8) - data)
                    io.avio_write(&data[..fctl_off])?;
                    // data = existing_fctl_chunk + APNG_FCTL_CHUNK_SIZE + 4
                    write_from = fctl + APNG_FCTL_CHUNK_SIZE + 4;
                    // memcpy(new_fctl_chunk, existing_fctl_chunk, 26)
                    new_fctl_chunk.copy_from_slice(&data[fctl..fctl + APNG_FCTL_CHUNK_SIZE]);
                    // Update frame control header with new delay
                    // (C AV_WB16 truncates the int delay to uint16_t.)
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let (dn, dd) = (delay.num as u16, delay.den as u16);
                    av_wb16(&mut new_fctl_chunk[20..], dn);
                    av_wb16(&mut new_fctl_chunk[22..], dd);
                    apng_write_chunk(io, FC_TL, &new_fctl_chunk)?;
                }
                self.prev_delay = delay;
            }

            // Write frame data
            io.avio_write(&data[write_from..data_end])?;
        }
        self.frame_number = self.frame_number.wrapping_add(1);

        // av_packet_unref(apng->prev_packet);
        // if (packet) av_packet_ref(apng->prev_packet, packet);
        self.prev_packet = packet.cloned();
        Ok(())
    }
}

impl Default for ApngMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputFormat for ApngMuxer {
    fn name(&self) -> &'static str {
        "apng"
    }

    fn long_name(&self) -> &'static str {
        "Animated Portable Network Graphics"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // C: format_context->streams[0]->codecpar (unchecked upstream).
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_EINVAL);
        };
        let par = &st.codecpar;

        if self.last_delay.num > i32::from(u16::MAX) || self.last_delay.den > i32::from(u16::MAX) {
            let (num, den, _) = av_reduce(
                i64::from(self.last_delay.num),
                i64::from(self.last_delay.den),
                i64::from(u16::MAX),
            );
            self.last_delay = AVRational::new(num, den);
            av_log(
                None,
                AV_LOG_WARNING,
                &format!(
                    "Last frame delay is too precise. Reducing to {}/{} ({:.6}).\n",
                    num,
                    den,
                    f64::from(num) / f64::from(den)
                ),
            );
        }

        wb64(io, PNGSIG)?;
        // Remaining headers are written when they are copied from the encoder

        if !par.extradata.is_empty() {
            // C: av_mallocz(extradata_size + AV_INPUT_BUFFER_PADDING_SIZE) +
            // memcpy; the port keeps only the logical bytes.
            self.extra_data.clone_from(&par.extradata);
            // C: int extra_data_size = par->extradata_size.
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let size = par.extradata.len() as i32;
            self.extra_data_size = size;
        }

        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if self.prev_packet.is_none() {
            // apng->prev_packet = av_packet_alloc();
            // av_packet_ref(apng->prev_packet, packet);
            // (av_packet_alloc failure -> AVERROR(ENOMEM) is not modellable.)
            self.prev_packet = Some(pkt.clone());
        } else {
            self.flush_packet(ctx, io, Some(pkt))?;
        }

        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream also skips the acTL patch when
        // (io_context->seekable & AVIO_SEEKABLE_NORMAL) is clear. Use
        // write_trailer_seekable / patch_actl with a seekable sink.
        self.flush_and_iend(ctx, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_APNG};
    use rustmpeg_format_core::avio::MemoryIo;

    fn ctx_with_extradata(extradata: &[u8]) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("test.apng");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_APNG;
        st.codecpar.extradata = extradata.to_vec();
        st.time_base = AVRational::new(1, 10);
        ctx
    }

    fn pkt(data: &[u8], dts: i64) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.dts = dts;
        p.pts = dts;
        p
    }

    /// Minimal PNG header chunks: IHDR(13) + pHYs(9), CRC computed.
    fn png_headers() -> Vec<u8> {
        let mut out = Vec::new();
        for (tag, body) in [
            (b"IHDR".as_slice(), [0u8; 13].to_vec()),
            (b"pHYs".as_slice(), [0u8; 9].to_vec()),
        ] {
            let mut chunk = Vec::new();
            chunk.extend_from_slice(&(body.len() as u32).to_be_bytes());
            chunk.extend_from_slice(tag);
            chunk.extend_from_slice(&body);
            let mut crc = !0u32;
            let table = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
            crc = av_crc(table, crc, tag);
            crc = av_crc(table, crc, &body);
            chunk.extend_from_slice(&(!crc).to_be_bytes());
            out.extend_from_slice(&chunk);
        }
        out
    }

    /// fcTL chunk with the given delay (26-byte payload).
    fn fctl_chunk(seq: u32, delay_num: u16, delay_den: u16) -> Vec<u8> {
        let mut body = [0u8; APNG_FCTL_CHUNK_SIZE];
        av_wb32(&mut body[..4], seq);
        av_wb32(&mut body[4..8], 1);
        av_wb32(&mut body[8..12], 1);
        av_wb16(&mut body[20..], delay_num);
        av_wb16(&mut body[22..], delay_den);
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(APNG_FCTL_CHUNK_SIZE as u32).to_be_bytes());
        chunk.extend_from_slice(b"fcTL");
        chunk.extend_from_slice(&body);
        let table = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
        let mut crc = av_crc(table, !0, b"fcTL");
        crc = av_crc(table, crc, &body);
        chunk.extend_from_slice(&(!crc).to_be_bytes());
        chunk
    }

    fn idat_chunk(payload: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        chunk.extend_from_slice(b"IDAT");
        chunk.extend_from_slice(payload);
        let table = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
        let mut crc = av_crc(table, !0, b"IDAT");
        crc = av_crc(table, crc, payload);
        chunk.extend_from_slice(&(!crc).to_be_bytes());
        chunk
    }

    #[test]
    fn find_chunk_walks_chain() {
        let headers = png_headers();
        let fctl = fctl_chunk(0, 1, 10);
        let idat = idat_chunk(b"xyz");
        let mut buf = headers.clone();
        buf.extend_from_slice(&fctl);
        buf.extend_from_slice(&idat);

        assert_eq!(apng_find_chunk(AC_TL, &buf), None);
        assert_eq!(apng_find_chunk(FC_TL, &buf), Some(headers.len()));
        // tag check reads the fourcc at b+4
        assert_eq!(apng_find_chunk(0x4944_4154, &buf), Some(headers.len() + fctl.len())); // IDAT
        assert_eq!(apng_find_chunk(I_END, &buf), None);
        // empty / truncated buffers are safe (C would read OOB)
        assert_eq!(apng_find_chunk(AC_TL, &[]), None);
        assert_eq!(apng_find_chunk(AC_TL, &[0, 0, 0]), None);
        assert_eq!(apng_find_chunk(AC_TL, &[0, 0, 0, 5, b'a', b'c']), None);
        // chunk length that overruns the buffer stops the walk
        let mut bad = Vec::new();
        bad.extend_from_slice(&[0, 0, 0, 0x7f]);
        bad.extend_from_slice(b"acTL");
        assert_eq!(apng_find_chunk(AC_TL, &bad), None);
        // zero-length chunk advances by 12 (a chunk needs its full 12 bytes
        // of length+tag+crc before the walk can reach the next one)
        let mut zl = Vec::new();
        zl.extend_from_slice(&[0, 0, 0, 0]);
        zl.extend_from_slice(b"xxxx");
        zl.extend_from_slice(&[0, 0, 0, 0]);
        zl.extend_from_slice(&[0, 0, 0, 0]);
        zl.extend_from_slice(b"acTL");
        zl.extend_from_slice(&[0, 0, 0, 0]);
        assert_eq!(apng_find_chunk(AC_TL, &zl), Some(12));
    }

    #[test]
    fn write_chunk_crc_and_layout() {
        let mut io = MemoryIo::new_writable();
        apng_write_chunk(&mut io, AC_TL, &[0, 0, 0, 4, 0, 0, 0, 1]).unwrap();
        let out = io.into_bytes();
        // length(4) + "acTL"(4) + payload(8) + crc(4) = 20 bytes
        assert_eq!(out.len(), 20);
        assert_eq!(&out[..4], &8u32.to_be_bytes());
        assert_eq!(&out[4..8], b"acTL");
        assert_eq!(&out[8..16], &[0, 0, 0, 4, 0, 0, 0, 1]);
        // CRC-32 of "acTL" + payload, verified against zlib in the oracle test
        let table = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
        let mut crc = av_crc(table, !0, b"acTL");
        crc = av_crc(table, crc, &[0, 0, 0, 4, 0, 0, 0, 1]);
        assert_eq!(&out[16..20], &(!crc).to_be_bytes());
        // empty payload (IEND)
        let mut io = MemoryIo::new_writable();
        apng_write_chunk(&mut io, I_END, &[]).unwrap();
        let out = io.into_bytes();
        assert_eq!(out.len(), 12);
        assert_eq!(&out[..4], &0u32.to_be_bytes());
        assert_eq!(&out[4..8], b"IEND");
    }

    #[test]
    fn single_frame_strips_fctl_and_actl() {
        // extradata with acTL + one packet with fcTL: plain PNG out.
        let mut extra = png_headers();
        extra.extend_from_slice(&{
            let mut c = Vec::new();
            c.extend_from_slice(&8u32.to_be_bytes());
            c.extend_from_slice(b"acTL");
            c.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1]);
            let table = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
            let mut crc = av_crc(table, !0, b"acTL");
            crc = av_crc(table, crc, &[0, 0, 0, 1, 0, 0, 0, 1]);
            c.extend_from_slice(&(!crc).to_be_bytes());
            c
        });
        let mut ctx = ctx_with_extradata(&extra);
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let packet = {
            let mut p = fctl_chunk(0, 1, 10);
            p.extend_from_slice(&idat_chunk(b"data"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &pkt(&packet, 0)).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        // PNG sig + headers + IDAT + IEND, no acTL/fcTL anywhere
        assert_eq!(&out[..8], &PNGSIG.to_be_bytes());
        let mut off = 8;
        let mut tags = Vec::new();
        while off + 8 <= out.len() {
            let ln = u32::from_be_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]) as usize;
            tags.push(&out[off + 4..off + 8]);
            off += 12 + ln;
        }
        assert_eq!(tags, vec![b"IHDR".as_slice(), b"pHYs".as_slice(), b"IDAT".as_slice(), b"IEND".as_slice()]);
        assert_eq!(off, out.len());
    }

    #[test]
    fn animated_writes_actl_and_rewrites_delay() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();

        // two packets, fcTL delays 0/0, dts step 1 in 1/10 -> delay 1/10
        let p0 = {
            let mut p = fctl_chunk(0, 0, 0);
            p.extend_from_slice(&idat_chunk(b"a"));
            p
        };
        let p1 = {
            let mut p = fctl_chunk(1, 0, 0);
            p.extend_from_slice(&idat_chunk(b"b"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &pkt(&p0, 0)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&p1, 1)).unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();

        let out = io.into_bytes();
        assert_eq!(&out[..8], &PNGSIG.to_be_bytes());
        // chunk walk: IHDR, pHYs, acTL(2,1), fcTL(1/10), IDAT, fcTL(1/10), IDAT, IEND
        let mut off = 8;
        let mut seen = Vec::new();
        while off + 8 <= out.len() {
            let ln = u32::from_be_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]) as usize;
            let tag = &out[off + 4..off + 8];
            let body = &out[off + 8..off + 8 + ln];
            if tag == b"acTL" {
                let nf = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                let pl = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                seen.push(format!("acTL({nf},{pl})"));
            } else if tag == b"fcTL" {
                let dn = u16::from_be_bytes([body[20], body[21]]);
                let dd = u16::from_be_bytes([body[22], body[23]]);
                seen.push(format!("fcTL({dn}/{dd})"));
            } else {
                seen.push(String::from_utf8_lossy(tag).into_owned());
            }
            off += 12 + ln;
        }
        assert_eq!(
            seen,
            vec!["IHDR", "pHYs", "acTL(2,1)", "fcTL(1/10)", "IDAT", "fcTL(1/10)", "IDAT", "IEND"]
        );
        assert_eq!(off, out.len());
    }

    #[test]
    fn fctl_wrong_length_is_invalid_data() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        // first packet ok
        let p0 = {
            let mut p = fctl_chunk(0, 0, 0);
            p.extend_from_slice(&idat_chunk(b"a"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &pkt(&p0, 0)).unwrap();
        // second packet carries an fcTL with a bogus length (25); it is only
        // checked when flushed (as prev_packet), i.e. on the next write or
        // the trailer.
        let mut bad = Vec::new();
        bad.extend_from_slice(&25u32.to_be_bytes());
        bad.extend_from_slice(b"fcTL");
        bad.extend_from_slice(&[0u8; 25]);
        bad.extend_from_slice(&[0u8; 4]);
        mux.write_packet(&mut ctx, &mut io, &pkt(&bad, 1)).unwrap();
        assert_eq!(
            mux.write_trailer(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn new_extradata_side_data_replaces_headers() {
        // No stream extradata; the first packet carries NEW_EXTRADATA.
        let mut ctx = ctx_with_extradata(&[]);
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let headers = png_headers();
        let mut p0 = AVPacket::new(&fctl_chunk(0, 0, 0));
        p0.dts = 0;
        p0.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, headers.clone()));
        let p1 = {
            let mut p = fctl_chunk(1, 0, 0);
            p.extend_from_slice(&idat_chunk(b"b"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &p0).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&p1, 1)).unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        // headers must appear right after the PNG signature
        assert_eq!(&out[8..8 + headers.len()], &headers[..]);
    }

    #[test]
    fn empty_new_extradata_side_data_is_ignored() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mut p0 = AVPacket::new(&fctl_chunk(0, 0, 0));
        p0.dts = 0;
        p0.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, Vec::new()));
        let p1 = {
            let mut p = fctl_chunk(1, 0, 0);
            p.extend_from_slice(&idat_chunk(b"b"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &p0).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&p1, 1)).unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        assert_eq!(&out[8..8 + headers.len()], &headers[..]);
    }

    #[test]
    fn last_delay_reduction_in_header() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new();
        // num > UINT16_MAX triggers av_reduce(100000, 1, 65535) = 65535/1
        mux.last_delay = AVRational::new(100_000, 1);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(mux.last_delay, AVRational::new(65535, 1));
        // the reduced delay is used for the final fcTL
        let p0 = {
            let mut p = fctl_chunk(0, 0, 0);
            p.extend_from_slice(&idat_chunk(b"a"));
            p
        };
        let p1 = {
            let mut p = fctl_chunk(1, 0, 0);
            p.extend_from_slice(&idat_chunk(b"b"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &pkt(&p0, 0)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&p1, 1)).unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        // find the last fcTL and check delay 65535/1
        let mut off = 8;
        let mut last_delay = None;
        while off + 8 <= out.len() {
            let ln = u32::from_be_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]) as usize;
            if &out[off + 4..off + 8] == b"fcTL" {
                let b = &out[off + 8..off + 8 + ln];
                last_delay = Some((
                    u16::from_be_bytes([b[20], b[21]]),
                    u16::from_be_bytes([b[22], b[23]]),
                ));
            }
            off += 12 + ln;
        }
        assert_eq!(last_delay, Some((65535, 1)));
    }

    #[test]
    fn prev_delay_fallback_without_final_delay() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new(); // final_delay 0/1 -> prev_delay fallback
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mk = |seq: u32| {
            let mut p = fctl_chunk(seq, 0, 0);
            p.extend_from_slice(&idat_chunk(b"x"));
            p
        };
        // dts steps of 2 in 1/10 -> 1/5
        mux.write_packet(&mut ctx, &mut io, &pkt(&mk(0), 0)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&mk(1), 2)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&mk(2), 4)).unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        let mut off = 8;
        let mut delays = Vec::new();
        while off + 8 <= out.len() {
            let ln = u32::from_be_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]) as usize;
            if &out[off + 4..off + 8] == b"fcTL" {
                let b = &out[off + 8..off + 8 + ln];
                delays.push((
                    u16::from_be_bytes([b[20], b[21]]),
                    u16::from_be_bytes([b[22], b[23]]),
                ));
            }
            off += 12 + ln;
        }
        // frame 0: (2-0)*1/10 = 1/5; frame 1: 1/5; frame 2 (final, no
        // final_delay): prev_delay = 1/5
        assert_eq!(delays, vec![(1, 5), (1, 5), (1, 5)]);
    }

    #[test]
    fn patch_actl_matches_seekable_trailer() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new();
        mux.plays = 3;
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mk = |seq: u32| {
            let mut p = fctl_chunk(seq, 1, 10);
            p.extend_from_slice(&idat_chunk(b"x"));
            p
        };
        mux.write_packet(&mut ctx, &mut io, &pkt(&mk(0), 0)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &pkt(&mk(1), 1)).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap(); // non-seekable: no patch
        let mut buf = io.into_bytes();
        // acTL still has the placeholder count (skip the 8-byte PNG signature)
        let actl = apng_find_chunk(AC_TL, &buf[8..]).unwrap() + 8;
        assert_eq!(&buf[actl + 8..actl + 12], &u32::MAX.to_be_bytes());
        mux.patch_actl(&mut buf).unwrap();
        assert_eq!(&buf[actl + 8..actl + 12], &2u32.to_be_bytes());
        assert_eq!(&buf[actl + 12..actl + 16], &3u32.to_be_bytes());
        // CRC over "acTL" + payload
        let table = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
        let mut crc = av_crc(table, !0, b"acTL");
        crc = av_crc(table, crc, &buf[actl + 8..actl + 16]);
        assert_eq!(&buf[actl + 16..actl + 20], &(!crc).to_be_bytes());
    }

    #[test]
    fn no_streams_is_einval() {
        let mut ctx = AVFormatContext::new("empty");
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut io), Err(AVERROR_EINVAL));
        assert!(io.as_bytes().is_empty());
    }

    #[test]
    fn trailer_without_packets_writes_sig_and_iend() {
        let headers = png_headers();
        let mut ctx = ctx_with_extradata(&headers);
        let mut mux = ApngMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        assert_eq!(out.len(), 8 + 12);
        assert_eq!(&out[..8], &PNGSIG.to_be_bytes());
        assert_eq!(&out[8..12], &0u32.to_be_bytes());
        assert_eq!(&out[12..16], b"IEND");
    }
}
