//! Raw AC-4 muxer — port of `libavformat/ac4enc.c` (`ff_ac4_muxer`),
//! FFmpeg release/9.1.
//!
//! The container is a sequence of self-delimiting frames; there is no file
//! header or trailer:
//!
//! ```text
//! u16  sync word, big endian: 0xAC40 (no CRC) or 0xAC41 (CRC present)
//! u16  payload size, big endian
//!      if size == 0xFFFF: u24 extended payload size, big endian
//! u8[payload_size]  the AC-4 frame payload (packet data, verbatim)
//! u16  CRC-16/ANSI, little endian (only when sync == 0xAC41)
//! ```
//!
//! `AVOutputFormat` registration (ac4enc.c):
//!
//! ```text
//! name            "ac4"
//! long_name       "raw AC-4"
//! mime_type       "audio/ac4"
//! extensions      "ac4"
//! priv_data_size  sizeof(AC4Context)
//! audio_codec     AV_CODEC_ID_AC4
//! video_codec     AV_CODEC_ID_NONE
//! subtitle_codec  AV_CODEC_ID_NONE
//! flags_internal  FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
//! write_packet    ac4_write_packet
//! write_header    NULL (generic avformat_write_header)
//! write_trailer   NULL (default no-op)
//! flags           AVFMT_NOTIMESTAMPS
//! priv_class      ac4_muxer_class (write_crc AVOption)
//! ```
//!
//! The `FF_OFMT_FLAG_*` stream checks and `AVFMT_NOTIMESTAMPS` are enforced
//! by the muxer core (`init_muxer` / `av_write_frame`), not by the callbacks,
//! and have no field in the local [`OutputFormat`] trait; they are exposed
//! here as constants so the registration is fully represented (same
//! convention as `astcenc.rs` / `a64.rs`).
//!
//! # Upstream traps (all verified against the ffmpeg 9.1 source)
//!
//! * **`pkt->size >= 0xffff` is the extended-size trigger, not `>`**: a
//!   65535-byte payload uses the `0xFFFF` + 24-bit form; 65534 uses the
//!   16-bit form.
//! * **`avio_wb24(pb, pkt->size)` truncates to 24 bits.** A payload of
//!   `0x1000000` (16 MiB) or larger is framed with a 24-bit size of
//!   `pkt->size & 0xFFFFFF` (0 for exactly 16 MiB). Upstream never validates
//!   this; the port reproduces the truncation bit-exactly.
//! * **The CRC is computed over the payload only** (not the sync word or the
//!   size field), with `av_crc(av_crc_get_table(AV_CRC_16_ANSI), 0, ...)`.
//!   The local `av_crc_with(AvCrcId::Crc16Ansi, ..)` returns the same
//!   byte-swapped word as C's `av_crc` for the non-reflected table (the
//!   AC-3/FLAC encoders `av_bswap16` it back), so the raw `u16` is written
//!   with `avio_wl16` exactly like upstream — the file bytes are the
//!   byte-swapped CRC in little-endian order.
//! * **Empty packets are dropped before any byte is written**
//!   (`if (!pkt->size) return 0;`), so a zero-length packet produces no
//!   frame at all (not even a sync word).
//! * **`write_crc` is an `AV_OPT_TYPE_BOOL` with default 0** and range
//!   [0,1]; the port models it as a `bool` field on the muxer.
//!
//! # Documented limits
//!
//! * `ff_ac4_muxer` has no `write_header`; the generic
//!   `avformat_write_header`/`init_muxer` path runs instead. The local
//!   [`OutputFormat`] trait requires a header callback, so the port models
//!   only the generic "No streams to mux were specified" check
//!   (`AVERROR(EINVAL)`) and sets the format name fields. The generic
//!   `init_muxer` audio checks (`sample_rate > 0`, `block_align`) are *not*
//!   reproduced — they live in the muxer core, not in `ac4enc.c`.
//! * `av_log` diagnostics are not modelled; error codes are.
//! * The muxer is stateless apart from the `write_crc` option; calling
//!   `write_header` twice is harmless (it writes nothing).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AC4, AV_CODEC_ID_NONE};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_format_core::mux::AVFMT_NOTIMESTAMPS;
use rustmpeg_util::{av_crc_with, AvCrcId, AVPacket};

/// `FF_OFMT_FLAG_MAX_ONE_OF_EACH` (libavformat/mux.h).
pub const FF_OFMT_FLAG_MAX_ONE_OF_EACH: i32 = 1 << 2;
/// `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` (libavformat/mux.h).
pub const FF_OFMT_FLAG_ONLY_DEFAULT_CODECS: i32 = 1 << 3;

/// `ff_ac4_muxer.flags_internal`.
pub const AC4_MUXER_FLAGS_INTERNAL: i32 =
    FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS;
/// `ff_ac4_muxer.flags` (`AVFMT_NOTIMESTAMPS`).
pub const AC4_MUXER_FLAGS: i32 = AVFMT_NOTIMESTAMPS;
/// `ff_ac4_muxer.mime_type`.
pub const AC4_MUXER_MIME_TYPE: &str = "audio/ac4";
/// `ff_ac4_muxer.extensions`.
pub const AC4_MUXER_EXTENSIONS: &str = "ac4";
/// `ff_ac4_muxer.audio_codec`.
pub const AC4_MUXER_AUDIO_CODEC: i32 = AV_CODEC_ID_AC4;
/// `ff_ac4_muxer.video_codec` (`AV_CODEC_ID_NONE`).
pub const AC4_MUXER_VIDEO_CODEC: i32 = AV_CODEC_ID_NONE;
/// `ff_ac4_muxer.subtitle_codec` (`AV_CODEC_ID_NONE`).
pub const AC4_MUXER_SUBTITLE_CODEC: i32 = AV_CODEC_ID_NONE;

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;
/// `AVERROR(EIO)`: short write (the local `AvioWrite` reports it; C's
/// `avio_write` is `void`).
const EIO: i32 = -5;

/// AC-4 sync word without CRC (`ac4enc.c`).
const SYNC_NO_CRC: u16 = 0xAC40;
/// AC-4 sync word with CRC (`ac4enc.c`).
const SYNC_CRC: u16 = 0xAC41;
/// Extended-size marker in the 16-bit size field (`ac4enc.c`).
const EXT_SIZE: u16 = 0xFFFF;

/// `AC4Context` (ac4enc.c) + the `ff_ac4_muxer` registration.
///
/// Stateless apart from the `write_crc` option; `priv_data_size` is
/// `sizeof(AC4Context)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ac4Muxer {
    /// `write_crc` AVOption (`AV_OPT_TYPE_BOOL`, default 0, range [0,1]):
    /// emit 0xAC41 sync words and a trailing CRC-16/ANSI per frame.
    pub write_crc: bool,
}

impl Default for Ac4Muxer {
    fn default() -> Self {
        // AVOption default: {.i64 = 0}.
        Self { write_crc: false }
    }
}

impl Ac4Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder for the `write_crc` AVOption.
    #[must_use]
    pub fn with_write_crc(write_crc: bool) -> Self {
        Self { write_crc }
    }
}

/// `avio_write` with the short-write check the local `AvioWrite` trait
/// exposes (upstream `avio_write` is `void`).
fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    if io.avio_write(data)? == data.len() {
        Ok(())
    } else {
        Err(EIO)
    }
}

/// `avio_wb16` (aviobuf.c): 2-byte big-endian write.
fn wb16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    write_all(io, &v.to_be_bytes())
}

/// `avio_wb24` (aviobuf.c): 3-byte big-endian write (low 24 bits of `v`).
fn wb24(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &[(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// `avio_wl16` (aviobuf.c): 2-byte little-endian write.
fn wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    write_all(io, &v.to_le_bytes())
}

impl OutputFormat for Ac4Muxer {
    fn name(&self) -> &'static str {
        "ac4"
    }

    fn long_name(&self) -> &'static str {
        "raw AC-4"
    }

    /// `ff_ac4_muxer` has no `write_header`; the generic
    /// `avformat_write_header`/`init_muxer` path runs instead. The local
    /// trait requires a header callback, so model the generic "No streams to
    /// mux were specified" check (`AVERROR(EINVAL)`) and set the format name
    /// fields (which `avformat_write_header` fills from `oformat`).
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(EINVAL);
        }
        ctx.format_name = "ac4".to_string();
        ctx.format_long_name = "raw AC-4".to_string();
        Ok(())
    }

    /// `ac4_write_packet` (ac4enc.c), literal port.
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // if (!pkt->size)
        //     return 0;
        if pkt.size() == 0 {
            return Ok(());
        }

        // if (ac4->write_crc)
        //     avio_wb16(pb, 0xAC41);
        // else
        //     avio_wb16(pb, 0xAC40);
        wb16(io, if self.write_crc { SYNC_CRC } else { SYNC_NO_CRC })?;

        // if (pkt->size >= 0xffff) {
        //     avio_wb16(pb, 0xffff);
        //     avio_wb24(pb, pkt->size);
        // } else {
        //     avio_wb16(pb, pkt->size);
        // }
        let size = pkt.size();
        if size >= usize::from(EXT_SIZE) {
            wb16(io, EXT_SIZE)?;
            // avio_wb24 writes the low 24 bits: upstream truncates payloads
            // >= 16 MiB (bit-exact port of the C behaviour).
            wb24(io, size as u32)?;
        } else {
            wb16(io, size as u16)?;
        }

        // avio_write(pb, pkt->data, pkt->size);
        write_all(io, pkt.data())?;

        // if (ac4->write_crc) {
        //     uint16_t crc = av_crc(av_crc_get_table(AV_CRC_16_ANSI), 0,
        //                           pkt->data, pkt->size);
        //     avio_wl16(pb, crc);
        // }
        if self.write_crc {
            let crc = av_crc_with(AvCrcId::Crc16Ansi, 0, pkt.data()) as u16;
            wl16(io, crc)?;
        }

        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // ff_ac4_muxer has no write_trailer: the default no-op applies.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVPacket;

    fn ctx_with_stream() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("out.ac4");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AC4;
        st.codecpar.sample_rate = 48000;
        ctx
    }

    fn mux_bytes(packets: &[&[u8]], write_crc: bool) -> Vec<u8> {
        let mut ctx = ctx_with_stream();
        let mut mux = Ac4Muxer::with_write_crc(write_crc);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for p in packets {
            let pkt = AVPacket::new(p);
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        io.into_bytes()
    }

    /// Reference frame builder mirroring the C source (used to cross-check
    /// the muxer, not to define correctness).
    fn frame(payload: &[u8], write_crc: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xAC, if write_crc { 0x41 } else { 0x40 }]);
        let n = payload.len();
        if n >= 0xFFFF {
            out.extend_from_slice(&[0xFF, 0xFF]);
            out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
        } else {
            out.extend_from_slice(&[(n >> 8) as u8, n as u8]);
        }
        out.extend_from_slice(payload);
        if write_crc {
            let crc = av_crc_with(AvCrcId::Crc16Ansi, 0, payload) as u16;
            out.extend_from_slice(&crc.to_le_bytes());
        }
        out
    }

    #[test]
    fn registration() {
        let mux = Ac4Muxer::new();
        assert_eq!(mux.name(), "ac4");
        assert_eq!(mux.long_name(), "raw AC-4");
        assert!(!mux.write_crc);
        assert!(Ac4Muxer::with_write_crc(true).write_crc);
        assert_eq!(AC4_MUXER_FLAGS_INTERNAL, 0b1100);
        assert_eq!(AC4_MUXER_FLAGS, 0x0080);
        assert_eq!(AC4_MUXER_MIME_TYPE, "audio/ac4");
        assert_eq!(AC4_MUXER_EXTENSIONS, "ac4");
        assert_eq!(AC4_MUXER_AUDIO_CODEC, AV_CODEC_ID_AC4);
        assert_eq!(AC4_MUXER_VIDEO_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(AC4_MUXER_SUBTITLE_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(FF_OFMT_FLAG_MAX_ONE_OF_EACH, 1 << 2);
        assert_eq!(FF_OFMT_FLAG_ONLY_DEFAULT_CODECS, 1 << 3);
    }

    #[test]
    fn empty_packet_writes_nothing() {
        for crc in [false, true] {
            assert!(mux_bytes(&[b""], crc).is_empty(), "crc={crc}");
        }
    }

    #[test]
    fn small_packets_byte_exact() {
        let cases: &[&[u8]] = &[b"\x01", b"\x01\x02\x03\x04", b"hello world"];
        for crc in [false, true] {
            let out = mux_bytes(cases, crc);
            let mut want = Vec::new();
            for c in cases {
                want.extend_from_slice(&frame(c, crc));
            }
            assert_eq!(out, want, "crc={crc}");
        }
    }

    #[test]
    fn extended_size_boundaries() {
        // 0xFFFE -> 16-bit form; 0xFFFF and 0x10000 -> extended form.
        let cases: &[&[u8]] = &[
            &vec![0xAA; 0xFFFE],
            &vec![0xBB; 0xFFFF],
            &vec![0xCC; 0x10000],
        ];
        for crc in [false, true] {
            let out = mux_bytes(cases, crc);
            let mut want = Vec::new();
            for c in cases {
                want.extend_from_slice(&frame(c, crc));
            }
            assert_eq!(out.len(), want.len(), "crc={crc}");
            assert_eq!(out, want, "crc={crc}");
        }
    }

    #[test]
    fn crc_known_answer() {
        // CRC-16/ANSI (poly 0x8005, init 0, non-reflected) of "123456789"
        // is 0xFEE8; av_crc returns the byte-swapped word 0xE8FE, which is
        // what the muxer writes little-endian (FE E8).
        let payload = b"123456789";
        let crc = av_crc_with(AvCrcId::Crc16Ansi, 0, payload);
        assert_eq!(crc, 0xE8FE);
        let out = mux_bytes(&[payload], true);
        assert_eq!(out, frame(payload, true));
        assert_eq!(&out[out.len() - 2..], b"\xfe\xe8");
    }

    #[test]
    fn size_24bit_truncation() {
        // avio_wb24(pb, pkt->size) keeps only the low 24 bits: a 16 MiB
        // payload is framed with extended size 0.
        let payload = vec![0xDD; 0x100_0000];
        let out = mux_bytes(&[&payload], false);
        assert_eq!(&out[..7], &[0xAC, 0x40, 0xFF, 0xFF, 0x00, 0x00, 0x00]);
        assert_eq!(out.len(), 7 + payload.len());
        assert_eq!(&out[7..], &payload[..]);
    }

    #[test]
    fn write_header_no_streams() {
        let mut ctx = AVFormatContext::new("empty");
        let mut io = MemoryIo::new_writable();
        assert_eq!(Ac4Muxer::new().write_header(&mut ctx, &mut io), Err(EINVAL));
        assert!(io.as_bytes().is_empty());
    }

    #[test]
    fn write_header_sets_format_name() {
        let mut ctx = ctx_with_stream();
        let mut io = MemoryIo::new_writable();
        Ac4Muxer::new().write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "ac4");
        assert_eq!(ctx.format_long_name, "raw AC-4");
        assert!(io.as_bytes().is_empty(), "no file header");
    }

    #[test]
    fn write_trailer_noop() {
        let mut ctx = ctx_with_stream();
        let mut io = MemoryIo::new_writable();
        let mut mux = Ac4Muxer::new();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let before = io.as_bytes().len();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(io.as_bytes().len(), before);
    }
}
