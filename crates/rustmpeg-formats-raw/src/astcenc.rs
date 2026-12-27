//! ASTC muxer (`.astc` container) - port of `libavformat/astcenc.c`
//! (`ff_astc_muxer`), FFmpeg release/9.1.
//!
//! The `.astc` container is a 16-byte header followed by the raw ASTC
//! bitstream. The header is taken verbatim from the encoder's extradata
//! (which it publishes in `.astc` form); the muxer writes it once, then the
//! single image packet. It is the write-side counterpart of the `astc`
//! demuxer ([`crate::astc::AstcDemuxer`]).
//!
//! `AVOutputFormat` registration (astcenc.c):
//!
//! ```text
//! name            "astc"
//! long_name       "ASTC (Adaptive Scalable Texture Compression)"
//! mime_type       "image/astc"
//! extensions      "astc"
//! audio_codec     AV_CODEC_ID_NONE
//! video_codec     AV_CODEC_ID_ASTC
//! subtitle_codec  AV_CODEC_ID_NONE
//! flags_internal  FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
//! priv_data_size  sizeof(ASTCMuxerContext)
//! write_header    astc_write_header
//! write_packet    astc_write_packet
//! flags           AVFMT_NOTIMESTAMPS
//! ```
//!
//! `write_trailer` is NULL upstream (the default no-op applies).
//!
//! The `FF_OFMT_FLAG_*` stream checks and `AVFMT_NOTIMESTAMPS` are enforced
//! by the muxer core (`init_muxer` / `av_write_frame`), not by the
//! callbacks, and have no field in the local [`OutputFormat`] trait; they
//! are exposed here as constants so the registration is fully represented.
//! The single-image restriction *is* enforced by `astc_write_packet` and is
//! ported.
//!
//! Documented limits:
//! * `astc_write_header` indexes `s->streams[0]` with no check (a context
//!   with no streams is UB upstream); the port returns `AVERROR(EINVAL)`.
//! * `avio_write` returns `void` upstream, so a short write is not diagnosed
//!   there; the local `AvioWrite` trait reports it and the port maps it to
//!   `AVERROR(EIO)`.
//! * The muxer does not validate the extradata contents (magic, block size,
//!   dimensions) - any 16 bytes are written. Validation lives in the encoder
//!   and the demuxer.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ASTC, AV_CODEC_ID_NONE};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_format_core::mux::AVFMT_NOTIMESTAMPS;
use rustmpeg_util::AVPacket;

/// `ASTC_HEADER_SIZE` (astcenc.c).
const ASTC_HEADER_SIZE: usize = 16;
/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;
/// `AVERROR(EIO)`.
const EIO: i32 = -5;

/// `FF_OFMT_FLAG_MAX_ONE_OF_EACH` (libavformat/mux.h).
pub const FF_OFMT_FLAG_MAX_ONE_OF_EACH: i32 = 1 << 2;
/// `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` (libavformat/mux.h).
pub const FF_OFMT_FLAG_ONLY_DEFAULT_CODECS: i32 = 1 << 3;

/// `ff_astc_muxer.flags_internal`.
pub const ASTC_MUXER_FLAGS_INTERNAL: i32 =
    FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS;
/// `ff_astc_muxer.flags` (`AVFMT_NOTIMESTAMPS`).
pub const ASTC_MUXER_FLAGS: i32 = AVFMT_NOTIMESTAMPS;
/// `ff_astc_muxer.mime_type`.
pub const ASTC_MUXER_MIME_TYPE: &str = "image/astc";
/// `ff_astc_muxer.extensions`.
pub const ASTC_MUXER_EXTENSIONS: &str = "astc";
/// `ff_astc_muxer.audio_codec` (`AV_CODEC_ID_NONE`).
pub const ASTC_MUXER_AUDIO_CODEC: i32 = AV_CODEC_ID_NONE;
/// `ff_astc_muxer.video_codec` (`AV_CODEC_ID_ASTC`).
pub const ASTC_MUXER_VIDEO_CODEC: i32 = AV_CODEC_ID_ASTC;
/// `ff_astc_muxer.subtitle_codec` (`AV_CODEC_ID_NONE`).
pub const ASTC_MUXER_SUBTITLE_CODEC: i32 = AV_CODEC_ID_NONE;

/// `ASTCMuxerContext` (astcenc.c).
#[derive(Debug, Default)]
pub struct AstcMuxer {
    /// `wrote_image`: set after the first (and only) image packet.
    wrote_image: bool,
}

impl AstcMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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

impl OutputFormat for AstcMuxer {
    fn name(&self) -> &'static str {
        "astc"
    }

    fn long_name(&self) -> &'static str {
        "ASTC (Adaptive Scalable Texture Compression)"
    }

    /// `astc_write_header`: write the first 16 extradata bytes verbatim.
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(EINVAL);
        };
        if st.codecpar.extradata.len() < ASTC_HEADER_SIZE {
            return Err(EINVAL);
        }
        write_all(io, &st.codecpar.extradata[..ASTC_HEADER_SIZE])
    }

    /// `astc_write_packet`: write the single image packet.
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // The container holds a single image; FF_OFMT_FLAG_MAX_ONE_OF_EACH
        // only limits the number of streams, so packets must be rejected
        // here.
        if self.wrote_image {
            return Err(EINVAL);
        }
        self.wrote_image = true;
        write_all(io, pkt.data())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // ff_astc_muxer has no write_trailer: the default no-op applies.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_util::{AVERROR_EOF, AVPacket};

    fn ctx_with_extradata(ed: Vec<u8>) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("out.astc");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_ASTC;
        st.codecpar.extradata = ed;
        ctx
    }

    /// The 16-byte `.astc` header the encoder publishes as extradata.
    fn astc_header(bx: u8, by: u8, w: u32, h: u32) -> Vec<u8> {
        let mut e = vec![0u8; 16];
        e[..4].copy_from_slice(&[0x13, 0xAB, 0xA1, 0x5C]);
        e[4] = bx;
        e[5] = by;
        e[6] = 1;
        e[7..10].copy_from_slice(&w.to_le_bytes()[..3]);
        e[10..13].copy_from_slice(&h.to_le_bytes()[..3]);
        e[13] = 1;
        e
    }

    #[test]
    fn name_and_long_name() {
        let mux = AstcMuxer::new();
        assert_eq!(mux.name(), "astc");
        assert_eq!(
            mux.long_name(),
            "ASTC (Adaptive Scalable Texture Compression)"
        );
    }

    #[test]
    fn format_registration_fields() {
        assert_eq!(ASTC_MUXER_MIME_TYPE, "image/astc");
        assert_eq!(ASTC_MUXER_EXTENSIONS, "astc");
        assert_eq!(ASTC_MUXER_AUDIO_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(ASTC_MUXER_VIDEO_CODEC, AV_CODEC_ID_ASTC);
        assert_eq!(ASTC_MUXER_SUBTITLE_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(FF_OFMT_FLAG_MAX_ONE_OF_EACH, 1 << 2);
        assert_eq!(FF_OFMT_FLAG_ONLY_DEFAULT_CODECS, 1 << 3);
        assert_eq!(
            ASTC_MUXER_FLAGS_INTERNAL,
            FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
        );
        assert_eq!(ASTC_MUXER_FLAGS, AVFMT_NOTIMESTAMPS);
        assert_eq!(AVFMT_NOTIMESTAMPS, 0x0080);
    }

    #[test]
    fn write_header_writes_16_byte_prefix() {
        // A 32-byte extradata: only the first 16 bytes are written.
        let mut ed = astc_header(4, 4, 8, 8);
        ed.extend_from_slice(&[0xAA; 16]);
        let mut ctx = ctx_with_extradata(ed.clone());
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), &ed[..16]);
    }

    #[test]
    fn write_header_rejects_short_extradata() {
        for len in [0usize, 1, 15] {
            let mut ctx = ctx_with_extradata(vec![0x5C; len]);
            let mut mux = AstcMuxer::new();
            let mut out = MemoryIo::new_writable();
            assert_eq!(
                mux.write_header(&mut ctx, &mut out),
                Err(EINVAL),
                "len {len}"
            );
            assert!(out.into_bytes().is_empty(), "len {len}");
        }
    }

    #[test]
    fn write_header_rejects_no_streams() {
        let mut ctx = AVFormatContext::new("out.astc");
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut out), Err(EINVAL));
        assert!(out.into_bytes().is_empty());
    }

    #[test]
    fn write_packet_writes_payload_once() {
        let mut ctx = ctx_with_extradata(astc_header(4, 4, 8, 8));
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let payload = [0x11, 0x22, 0x33, 0x44];
        let pkt = AVPacket::new(&payload);
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        let mut want = astc_header(4, 4, 8, 8);
        want.extend_from_slice(&payload);
        assert_eq!(out.into_bytes(), want);
    }

    #[test]
    fn write_packet_rejects_second_image() {
        let mut ctx = ctx_with_extradata(astc_header(4, 4, 8, 8));
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let pkt = AVPacket::new(&[1, 2, 3]);
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        let before = out.as_bytes().to_vec();
        assert_eq!(
            mux.write_packet(&mut ctx, &mut out, &pkt),
            Err(EINVAL)
        );
        assert_eq!(out.as_bytes(), &before[..]);
    }

    #[test]
    fn write_packet_empty_payload_marks_image() {
        let mut ctx = ctx_with_extradata(astc_header(4, 4, 8, 8));
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let pkt = AVPacket::new(&[]);
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        assert_eq!(out.as_bytes().len(), 16);
        // The empty packet still latched wrote_image.
        let pkt = AVPacket::new(&[1]);
        assert_eq!(
            mux.write_packet(&mut ctx, &mut out, &pkt),
            Err(EINVAL)
        );
    }

    #[test]
    fn write_trailer_is_noop() {
        let mut ctx = ctx_with_extradata(astc_header(4, 4, 8, 8));
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes().len(), 16);
    }

    #[test]
    fn roundtrip_with_astc_demuxer() {
        // 4x4 blocks, 8x8 image -> 4 blocks -> 64 payload bytes.
        let mut data = astc_header(4, 4, 8, 8);
        data.extend((0..64u8).map(|i| i.wrapping_mul(7) ^ 0x5A));

        let mut demux = crate::astc::AstcDemuxer::new();
        let mut in_ctx = AVFormatContext::new("in.astc");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut in_ctx, &mut io).unwrap();
        let pkt = demux.read_packet(&mut in_ctx, &mut io).unwrap();
        assert_eq!(pkt.size(), 64);
        // AVPacket has no PartialEq: compare the Result's error only.
        assert_eq!(
            demux.read_packet(&mut in_ctx, &mut io).map(|_| ()),
            Err(AVERROR_EOF)
        );

        let mut mux = AstcMuxer::new();
        let mut out_ctx = AVFormatContext::new("out.astc");
        out_ctx.streams = in_ctx.streams.clone();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut out_ctx, &mut out).unwrap();
        mux.write_packet(&mut out_ctx, &mut out, &pkt).unwrap();
        mux.write_trailer(&mut out_ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), data);
    }
}
