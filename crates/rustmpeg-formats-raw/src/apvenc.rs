//! APV muxer - port of `libavformat/apvenc.c` (`ff_apv_muxer`), `FFmpeg`
//! release/9.1.
//!
//! The `.apv` container is the raw APV (Advanced Professional Video)
//! bitstream: a sequence of access units, each stored as a 4-byte
//! big-endian length followed by the access-unit payload. There is no file
//! header and no trailer. The whole write side is a single callback:
//!
//! ```c
//! static int apv_write_packet(AVFormatContext *s, AVPacket *pkt)
//! {
//!     avio_wb32(s->pb, pkt->size);
//!     avio_write(s->pb, pkt->data, pkt->size);
//!     return 0;
//! }
//! ```
//!
//! `AVOutputFormat` registration (`ff_apv_muxer`):
//!
//! ```text
//! name            "apv"
//! long_name       "APV raw bitstream"
//! extensions      "apv"
//! audio_codec     AV_CODEC_ID_NONE
//! video_codec     AV_CODEC_ID_APV
//! subtitle_codec  AV_CODEC_ID_NONE
//! flags           AVFMT_NOTIMESTAMPS
//! flags_internal  FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
//! write_header    NULL (default no-op)
//! write_packet    apv_write_packet
//! write_trailer   NULL (default no-op)
//! ```
//!
//! The read side lives in [`crate::apv`] (`ff_apv_demuxer`, apvdec.c).
//!
//! # Documented limits
//!
//! * `ff_apv_muxer` has no `write_header` / `write_trailer` (both NULL):
//!   the local [`OutputFormat`] trait requires both, so they are no-ops.
//!   The `FF_OFMT_FLAG_MAX_ONE_OF_EACH` / `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`
//!   stream checks and `AVFMT_NOTIMESTAMPS` are enforced by the generic
//!   `init_muxer` / `av_write_frame` core, not by the callbacks, and have
//!   no field in the local trait; they are exposed as constants.
//! * C's `avio_write` is `void`: a short write is not diagnosed there. The
//!   local `AvioWrite` trait returns the byte count, which the port ignores
//!   (only `Err` propagates), matching the other raw muxers (`rawvideo`,
//!   `adx`, `a64`, `oma`).
//! * `pkt->size` is a C `int`; the port keeps the low 32 bits
//!   (`usize as u32`) exactly like the `int` -> `unsigned int` conversion
//!   performed by `avio_wb32`. Negative sizes are impossible for a valid
//!   `AVPacket`.
//! * The muxer is stateless (`priv_data_size` is 0): it does not validate
//!   the codec id, the stream count, or the packet contents. The APV
//!   bitstream itself is validated by the encoder and the demuxer.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APV, AV_CODEC_ID_NONE};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_format_core::mux::AVFMT_NOTIMESTAMPS;
use rustmpeg_util::AVPacket;

/// `FF_OFMT_FLAG_MAX_ONE_OF_EACH` (libavformat/mux.h).
pub const FF_OFMT_FLAG_MAX_ONE_OF_EACH: i32 = 1 << 2;
/// `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` (libavformat/mux.h).
pub const FF_OFMT_FLAG_ONLY_DEFAULT_CODECS: i32 = 1 << 3;

/// `ff_apv_muxer.flags_internal`.
pub const APV_MUXER_FLAGS_INTERNAL: i32 =
    FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS;
/// `ff_apv_muxer.flags` (`AVFMT_NOTIMESTAMPS`).
pub const APV_MUXER_FLAGS: i32 = AVFMT_NOTIMESTAMPS;
/// `ff_apv_muxer.extensions`.
pub const APV_MUXER_EXTENSIONS: &str = "apv";
/// `ff_apv_muxer.audio_codec` (`AV_CODEC_ID_NONE`).
pub const APV_MUXER_AUDIO_CODEC: i32 = AV_CODEC_ID_NONE;
/// `ff_apv_muxer.video_codec` (`AV_CODEC_ID_APV`).
pub const APV_MUXER_VIDEO_CODEC: i32 = AV_CODEC_ID_APV;
/// `ff_apv_muxer.subtitle_codec` (`AV_CODEC_ID_NONE`).
pub const APV_MUXER_SUBTITLE_CODEC: i32 = AV_CODEC_ID_NONE;

/// The APV raw bitstream muxer (`ff_apv_muxer`). Stateless: `priv_data_size`
/// is 0.
#[derive(Debug, Default)]
pub struct ApvMuxer;

impl ApvMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for ApvMuxer {
    fn name(&self) -> &'static str {
        "apv"
    }

    fn long_name(&self) -> &'static str {
        "APV raw bitstream"
    }

    /// `ff_apv_muxer` has no `write_header` (NULL): the default no-op
    /// applies. The format name fields are a local convenience (the crate's
    /// `AVFormatContext` mirrors the demuxer-side naming).
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        ctx.format_name = "apv".to_string();
        ctx.format_long_name = "APV raw bitstream".to_string();
        Ok(())
    }

    /// `apv_write_packet`:
    ///
    /// ```c
    /// avio_wb32(s->pb, pkt->size);
    /// avio_write(s->pb, pkt->data, pkt->size);
    /// return 0;
    /// ```
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // avio_wb32(s->pb, pkt->size): C converts the int pkt->size to
        // unsigned int (low 32 bits) and writes it big-endian.
        #[allow(clippy::cast_possible_truncation)]
        let size = pkt.size() as u32;
        io.avio_write(&size.to_be_bytes())?;
        // avio_write(s->pb, pkt->data, pkt->size): void in C, so a short
        // write is not diagnosed; only Err propagates.
        io.avio_write(pkt.data())?;
        Ok(())
    }

    /// `ff_apv_muxer` has no `write_trailer` (NULL): the default no-op
    /// applies.
    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_util::AVERROR_EOF;

    fn ctx_with_stream() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("out.apv");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_APV;
        ctx
    }

    #[test]
    fn name_and_long_name() {
        let mux = ApvMuxer::new();
        assert_eq!(mux.name(), "apv");
        assert_eq!(mux.long_name(), "APV raw bitstream");
    }

    #[test]
    fn format_registration_fields() {
        assert_eq!(APV_MUXER_EXTENSIONS, "apv");
        assert_eq!(APV_MUXER_AUDIO_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(APV_MUXER_VIDEO_CODEC, AV_CODEC_ID_APV);
        assert_eq!(APV_MUXER_SUBTITLE_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(FF_OFMT_FLAG_MAX_ONE_OF_EACH, 1 << 2);
        assert_eq!(FF_OFMT_FLAG_ONLY_DEFAULT_CODECS, 1 << 3);
        assert_eq!(
            APV_MUXER_FLAGS_INTERNAL,
            FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
        );
        assert_eq!(APV_MUXER_FLAGS, AVFMT_NOTIMESTAMPS);
        assert_eq!(AVFMT_NOTIMESTAMPS, 0x0080);
    }

    #[test]
    fn write_header_is_noop() {
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        assert_eq!(out.as_bytes(), b"");
        assert_eq!(ctx.format_name, "apv");
        assert_eq!(ctx.format_long_name, "APV raw bitstream");
    }

    #[test]
    fn write_packet_prefixes_size_be() {
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let payload = [0xDE, 0xAD, 0xBE, 0xEF, 0x01];
        let pkt = AVPacket::new(&payload);
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        assert_eq!(
            out.into_bytes(),
            [0x00, 0x00, 0x00, 0x05, 0xDE, 0xAD, 0xBE, 0xEF, 0x01]
        );
    }

    #[test]
    fn write_packet_empty_payload() {
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let pkt = AVPacket::new(&[]);
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        assert_eq!(out.into_bytes(), [0x00, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn write_packet_multiple_packets() {
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        for payload in [&b"a"[..], &b"bb"[..], &b"ccc"[..]] {
            let pkt = AVPacket::new(payload);
            mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        }
        assert_eq!(
            out.into_bytes(),
            [
                0x00, 0x00, 0x00, 0x01, b'a', 0x00, 0x00, 0x00, 0x02, b'b', b'b', 0x00, 0x00, 0x00,
                0x03, b'c', b'c', b'c',
            ]
        );
    }

    #[test]
    fn write_trailer_is_noop() {
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), b"");
    }

    /// `avio_write` failure propagates (C stores it in `s->error`).
    #[test]
    fn write_packet_propagates_io_error() {
        struct FailingIo;
        impl AvioWrite for FailingIo {
            fn avio_write(&mut self, _data: &[u8]) -> Result<usize, i32> {
                Err(-5) // AVERROR(EIO)
            }
            fn avio_flush(&mut self) -> Result<(), i32> {
                Ok(())
            }
            fn avio_tell(&mut self) -> i64 {
                0
            }
        }
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = FailingIo;
        assert_eq!(mux.write_header(&mut ctx, &mut out), Ok(()));
        let pkt = AVPacket::new(b"x");
        assert_eq!(mux.write_packet(&mut ctx, &mut out, &pkt), Err(-5));
    }

    /// A short write is silently ignored, exactly like C's `void avio_write`.
    #[test]
    fn write_packet_ignores_short_write() {
        struct ShortIo;
        impl AvioWrite for ShortIo {
            fn avio_write(&mut self, _data: &[u8]) -> Result<usize, i32> {
                Ok(0)
            }
            fn avio_flush(&mut self) -> Result<(), i32> {
                Ok(())
            }
            fn avio_tell(&mut self) -> i64 {
                0
            }
        }
        let mut ctx = ctx_with_stream();
        let mut mux = ApvMuxer::new();
        let mut out = ShortIo;
        mux.write_header(&mut ctx, &mut out).unwrap();
        let pkt = AVPacket::new(b"x");
        assert_eq!(mux.write_packet(&mut ctx, &mut out, &pkt), Ok(()));
    }

    /// Demux -> mux roundtrip over a hand-built size-prefixed bitstream.
    /// The crate demuxer only checks the `aPv1` signature per access unit
    /// (plus `pbu_size >= 16` in `read_header`).
    #[test]
    fn demux_mux_roundtrip() {
        use crate::apv::ApvDemuxer;

        // AU1: 24 bytes = 'aPv1' + pbu_size(16) + 16 zero bytes.
        let au1 = b"aPv1"
            .iter()
            .copied()
            .chain([0u8, 0, 0, 16])
            .chain(std::iter::repeat_n(0u8, 16))
            .collect::<Vec<u8>>();
        // AU2: 25 bytes = 'aPv1' + 3 tag bytes + 18 filler bytes.
        let au2 = b"aPv1xyz"
            .iter()
            .copied()
            .chain(std::iter::repeat_n(0xAAu8, 18))
            .collect::<Vec<u8>>();
        let mut data = Vec::new();
        for payload in [&au1[..], &au2[..]] {
            data.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_be_bytes());
            data.extend_from_slice(payload);
        }

        let mut demux = ApvDemuxer::new();
        let mut ctx = AVFormatContext::new("in.apv");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut packets = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p.data().to_vec()),
                Err(AVERROR_EOF) => break,
                Err(e) => panic!("demux error {e}"),
            }
        }
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].len(), 24);
        assert_eq!(packets[1].len(), 25);

        let mut mux = ApvMuxer::new();
        let mut out_ctx = AVFormatContext::new("out.apv");
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut out_ctx, &mut out).unwrap();
        for p in &packets {
            let pkt = AVPacket::new(p);
            mux.write_packet(&mut out_ctx, &mut out, &pkt).unwrap();
        }
        mux.write_trailer(&mut out_ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), data);
    }
}
