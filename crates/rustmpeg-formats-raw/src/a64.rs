//! a64 muxer - port of `libavformat/a64.c` (`ff_a64_muxer`), FFmpeg
//! release/9.1.
//!
//! The `.a64` container is the raw output of the `a64multi` / `a64multi5`
//! Commodore 64 multicolor charset encoders: a 2-byte load address followed
//! by the encoder packets verbatim. There is no a64 demuxer upstream (the
//! format is mux-only), so the oracle is the ffmpeg CLI muxer.
//!
//! `AVOutputFormat` registration (a64.c):
//!
//! ```text
//! name            "a64"
//! long_name       "a64 - video for Commodore 64"
//! extensions      "a64, A64"   (note the space after the comma, upstream)
//! video_codec     AV_CODEC_ID_A64_MULTI
//! audio_codec     AV_CODEC_ID_NONE
//! subtitle_codec  AV_CODEC_ID_NONE
//! flags_internal  FF_OFMT_FLAG_MAX_ONE_OF_EACH
//! write_header    a64_write_header
//! write_packet    ff_raw_write_packet
//! write_trailer   NULL (default no-op)
//! ```
//!
//! # Upstream traps (all verified against the ffmpeg 9.1 CLI)
//!
//! * **Only 2 of the 5 header bytes are written.** `a64_write_header` builds
//!   `uint8_t header[5]` (load address, mode, charset lifetime, fps) but
//!   calls `avio_write(s->pb, header, 2)`: the file starts with the 2-byte
//!   load address `00 40` and the encoder packets follow immediately. The
//!   mode / lifetime / fps bytes are computed and discarded.
//! * `header[3] = AV_RB32(par->extradata)` assigns a `uint32_t` to a
//!   `uint8_t`: only the low byte survives (i.e. `extradata[3]`).
//! * The extradata check (`extradata_size < 4`, logging "Missing
//!   extradata") runs *before* the `codec_id` switch, so a stream without
//!   extradata reports the missing-extradata error even when its codec is
//!   also wrong (observed with `-c:v copy` from rawvideo).
//! * `FF_OFMT_FLAG_MAX_ONE_OF_EACH` (exactly one video stream, no audio /
//!   subtitle / data streams) is enforced by the generic `init_muxer`
//!   before `write_header`, not by the callbacks; the local [`OutputFormat`]
//!   trait has no such field, so it is exposed as
//!   [`FF_OFMT_FLAG_MAX_ONE_OF_EACH`] / [`A64_MUXER_FLAGS_INTERNAL`] only
//!   (same convention as `astcenc.rs`).
//! * `ff_raw_write_packet` is `avio_write(s->pb, pkt->data, pkt->size);
//!   return 0;`. C's `avio_write` is `void`, so the local short-write byte
//!   count is ignored; only `Err` propagates.
//!
//! # Documented limits
//!
//! * `a64_write_header` dereferences `s->streams[0]` unconditionally (UB
//!   upstream with no streams); the port returns `AVERROR(EINVAL)`, matching
//!   the generic `init_muxer` "No streams to mux were specified" check that
//!   runs first upstream.
//! * The muxer is stateless (`priv_data_size` is 0): calling `write_header`
//!   twice appends the 2-byte load address twice, exactly like upstream.
//! * `av_log` ("Missing extradata") is not modelled; the error code is.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_A64_MULTI, AV_CODEC_ID_A64_MULTI5, AV_CODEC_ID_NONE,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::intreadwrite::av_rb32;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

/// `FF_OFMT_FLAG_MAX_ONE_OF_EACH` (libavformat/mux.h).
pub const FF_OFMT_FLAG_MAX_ONE_OF_EACH: i32 = 1 << 2;

/// `ff_a64_muxer.flags_internal`.
pub const A64_MUXER_FLAGS_INTERNAL: i32 = FF_OFMT_FLAG_MAX_ONE_OF_EACH;
/// `ff_a64_muxer.extensions` (the space after the comma is upstream).
pub const A64_MUXER_EXTENSIONS: &str = "a64, A64";
/// `ff_a64_muxer.video_codec`.
pub const A64_MUXER_VIDEO_CODEC: i32 = AV_CODEC_ID_A64_MULTI;
/// `ff_a64_muxer.audio_codec` (`AV_CODEC_ID_NONE`).
pub const A64_MUXER_AUDIO_CODEC: i32 = AV_CODEC_ID_NONE;
/// `ff_a64_muxer.subtitle_codec` (`AV_CODEC_ID_NONE`).
pub const A64_MUXER_SUBTITLE_CODEC: i32 = AV_CODEC_ID_NONE;

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;
/// `a64_write_header`'s `uint8_t header[5]`.
const HEADER_SIZE: usize = 5;

/// The `a64` muxer (`ff_a64_muxer`). Stateless: `priv_data_size` is 0.
#[derive(Debug, Default)]
pub struct A64Muxer;

impl A64Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

/// `a64_write_header`'s header construction (the `uint8_t header[5]`
/// initialiser plus the `codec_id` switch). Returns the full 5-byte header;
/// the caller writes only `header[..2]` (upstream quirk, see module docs).
///
/// The extradata check runs before the switch, exactly like C.
fn build_header(par: &AVCodecParameters) -> Result<[u8; HEADER_SIZE], i32> {
    // uint8_t header[5] = { 0x00, 0x40, 0x00, 0x00, 0x00 };
    let mut header = [0x00, 0x40, 0x00, 0x00, 0x00];

    if par.extradata.len() < 4 {
        // av_log(s, AV_LOG_ERROR, "Missing extradata\n");
        return Err(AVERROR_INVALIDDATA);
    }

    match par.codec_id {
        AV_CODEC_ID_A64_MULTI => {
            header[2] = 0x00;
            // uint32_t -> uint8_t assignment: keeps the low byte.
            header[3] = av_rb32(&par.extradata[..4]) as u8;
            header[4] = 2;
        }
        AV_CODEC_ID_A64_MULTI5 => {
            header[2] = 0x01;
            header[3] = av_rb32(&par.extradata[..4]) as u8;
            header[4] = 3;
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(header)
}

impl OutputFormat for A64Muxer {
    fn name(&self) -> &'static str {
        "a64"
    }

    fn long_name(&self) -> &'static str {
        "a64 - video for Commodore 64"
    }

    /// `a64_write_header`: write the 2-byte load address (upstream writes
    /// only `header[0..2]` of the 5-byte header it builds).
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let header = {
            // a64_write_header dereferences s->streams[0] with no check
            // (UB upstream); the generic init_muxer "No streams to mux"
            // check returns AVERROR(EINVAL) before the callback.
            let Some(st) = ctx.streams.first() else {
                return Err(EINVAL);
            };
            build_header(&st.codecpar)?
        };
        // avio_write(s->pb, header, 2);
        io.avio_write(&header[..2])?;
        // avformat_write_header sets these from oformat->name/long_name.
        ctx.format_name = "a64".to_string();
        ctx.format_long_name = "a64 - video for Commodore 64".to_string();
        Ok(())
    }

    /// `ff_raw_write_packet`: `avio_write(s->pb, pkt->data, pkt->size);
    /// return 0;`. C's `avio_write` is `void`, so the local short-write
    /// count is ignored; only `Err` propagates.
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // ff_a64_muxer has no write_trailer: the default no-op applies.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_RAWVIDEO, AVMEDIA_TYPE_VIDEO};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVPacket;

    fn ctx_with(codec_id: i32, extradata: Vec<u8>) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("out.a64");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = codec_id;
        st.codecpar.extradata = extradata;
        ctx
    }

    /// The 32-byte multicolor header the a64multi encoder publishes as
    /// extradata: lifetime BE at 0, INTERLACED (1) at 16.
    fn a64_extradata(lifetime: u32) -> Vec<u8> {
        let mut e = vec![0u8; 32];
        e[..4].copy_from_slice(&lifetime.to_be_bytes());
        e[16..20].copy_from_slice(&1u32.to_be_bytes());
        e
    }

    #[test]
    fn name_and_long_name() {
        let mux = A64Muxer::new();
        assert_eq!(mux.name(), "a64");
        assert_eq!(mux.long_name(), "a64 - video for Commodore 64");
    }

    #[test]
    fn registration_fields() {
        assert_eq!(A64_MUXER_EXTENSIONS, "a64, A64");
        assert_eq!(A64_MUXER_VIDEO_CODEC, AV_CODEC_ID_A64_MULTI);
        assert_eq!(A64_MUXER_AUDIO_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(A64_MUXER_SUBTITLE_CODEC, AV_CODEC_ID_NONE);
        assert_eq!(A64_MUXER_FLAGS_INTERNAL, FF_OFMT_FLAG_MAX_ONE_OF_EACH);
        assert_eq!(FF_OFMT_FLAG_MAX_ONE_OF_EACH, 1 << 2);
    }

    #[test]
    fn build_header_multi() {
        // lifetime 4 -> extradata 00 00 00 04 -> AV_RB32 = 4 -> header[3].
        let ctx = ctx_with(AV_CODEC_ID_A64_MULTI, a64_extradata(4));
        assert_eq!(
            build_header(&ctx.streams[0].codecpar),
            Ok([0x00, 0x40, 0x00, 0x04, 0x02])
        );
    }

    #[test]
    fn build_header_multi5() {
        let ctx = ctx_with(AV_CODEC_ID_A64_MULTI5, a64_extradata(2));
        assert_eq!(
            build_header(&ctx.streams[0].codecpar),
            Ok([0x00, 0x40, 0x01, 0x02, 0x03])
        );
    }

    #[test]
    fn build_header_truncates_rb32_to_u8() {
        // header[3] = AV_RB32(extradata) as u8: only extradata[3] survives.
        let ed = [0x11u8, 0x22, 0x33, 0x44];
        let mut full = a64_extradata(0);
        full[..4].copy_from_slice(&ed);
        let ctx = ctx_with(AV_CODEC_ID_A64_MULTI, full);
        let h = build_header(&ctx.streams[0].codecpar).unwrap();
        assert_eq!(h[3], 0x44);

        let mut full = a64_extradata(0);
        full[..4].copy_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
        let ctx = ctx_with(AV_CODEC_ID_A64_MULTI, full);
        let h = build_header(&ctx.streams[0].codecpar).unwrap();
        assert_eq!(h[3], 0xFC);
    }

    #[test]
    fn build_header_rejects_short_extradata() {
        // The extradata check runs before the codec switch.
        for len in [0usize, 1, 2, 3] {
            let ctx = ctx_with(AV_CODEC_ID_A64_MULTI, vec![0xAA; len]);
            assert_eq!(
                build_header(&ctx.streams[0].codecpar),
                Err(AVERROR_INVALIDDATA),
                "len {len}"
            );
        }
        // ... even for a codec id that would be rejected anyway.
        let ctx = ctx_with(AV_CODEC_ID_H264, vec![0xAA; 3]);
        assert_eq!(
            build_header(&ctx.streams[0].codecpar),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn build_header_rejects_other_codecs() {
        for codec in [AV_CODEC_ID_NONE, AV_CODEC_ID_RAWVIDEO, AV_CODEC_ID_H264] {
            let ctx = ctx_with(codec, a64_extradata(4));
            assert_eq!(
                build_header(&ctx.streams[0].codecpar),
                Err(AVERROR_INVALIDDATA),
                "codec {codec}"
            );
        }
    }

    #[test]
    fn write_header_writes_only_two_bytes() {
        // Upstream quirk: the 5-byte header is built but avio_write(..., 2)
        // writes only the load address (verified against ffmpeg 9.1 CLI).
        for codec in [AV_CODEC_ID_A64_MULTI, AV_CODEC_ID_A64_MULTI5] {
            let mut ctx = ctx_with(codec, a64_extradata(4));
            let mut mux = A64Muxer::new();
            let mut out = MemoryIo::new_writable();
            mux.write_header(&mut ctx, &mut out).unwrap();
            assert_eq!(out.into_bytes(), &[0x00, 0x40], "codec {codec}");
            assert_eq!(ctx.format_name, "a64");
            assert_eq!(ctx.format_long_name, "a64 - video for Commodore 64");
        }
    }

    #[test]
    fn write_header_is_stateless() {
        // priv_data_size is 0: a second write_header appends 2 more bytes.
        let mut ctx = ctx_with(AV_CODEC_ID_A64_MULTI, a64_extradata(4));
        let mut mux = A64Muxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_header(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), &[0x00, 0x40, 0x00, 0x40]);
    }

    #[test]
    fn write_header_errors_write_nothing() {
        let mut mux = A64Muxer::new();
        // Short extradata.
        let mut ctx = ctx_with(AV_CODEC_ID_A64_MULTI, vec![0; 3]);
        let mut out = MemoryIo::new_writable();
        assert_eq!(
            mux.write_header(&mut ctx, &mut out),
            Err(AVERROR_INVALIDDATA)
        );
        assert!(out.into_bytes().is_empty());
        // Wrong codec id (extradata present).
        let mut ctx = ctx_with(AV_CODEC_ID_RAWVIDEO, a64_extradata(4));
        let mut out = MemoryIo::new_writable();
        assert_eq!(
            mux.write_header(&mut ctx, &mut out),
            Err(AVERROR_INVALIDDATA)
        );
        assert!(out.into_bytes().is_empty());
        // No streams (UB upstream; init_muxer would return EINVAL).
        let mut ctx = AVFormatContext::new("out.a64");
        let mut out = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut out), Err(EINVAL));
        assert!(out.into_bytes().is_empty());
    }

    #[test]
    fn write_packet_verbatim() {
        let mut ctx = ctx_with(AV_CODEC_ID_A64_MULTI, a64_extradata(4));
        let mut mux = A64Muxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        for payload in [&[0x11, 0x22, 0x33][..], &[], &[0xAA; 300][..]] {
            let pkt = AVPacket::new(payload);
            mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        }
        let mut want = vec![0x00, 0x40];
        want.extend_from_slice(&[0x11, 0x22, 0x33]);
        want.extend_from_slice(&[0xAA; 300]);
        assert_eq!(out.into_bytes(), want);
    }

    #[test]
    fn write_trailer_is_noop() {
        let mut ctx = ctx_with(AV_CODEC_ID_A64_MULTI, a64_extradata(4));
        let mut mux = A64Muxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), &[0x00, 0x40]);
    }
}
