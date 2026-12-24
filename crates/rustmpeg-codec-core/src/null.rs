//! `libavcodec/null.c` - literal port of the null codecs (`vnull`/`anull`)
//! of `FFmpeg` release/9.1.
//!
//! # Coverage
//!
//! * `null_decode()` and `null_encode()` callbacks.
//! * The four static `FFCodec` objects:
//!   [`FF_VNULL_DECODER`], [`FF_ANULL_DECODER`], [`FF_VNULL_ENCODER`] and
//!   [`FF_ANULL_ENCODER`] with their upstream names, long names, media
//!   types, IDs and capabilities.
//! * The `anull` encoder supported sample format list
//!   ([`ANULL_ENCODER_SAMPLE_FMTS`]).
//! * [`NullDecoder`] / [`NullEncoder`] implementing the local
//!   [`Decoder`] / [`Encoder`] traits, and [`register_null_codecs`] to
//!   register all four on a [`CodecRegistry`].
//!
//! # Mapping onto the local model
//!
//! In C `null_decode` returns `avpkt->size` and sets `*got_frame = 0`:
//! the packet is consumed and no frame is produced. In the local trait model
//! the packet size is not part of `Decoder::send_packet`'s `Result<(), i32>`;
//! [`null_decode`] exposes the exact C return value and
//! [`NullDecoder::send_packet`] maps every non-negative result to `Ok(())`.
//! `receive_frame()` / `receive_packet()` then return
//! `AVERROR(EAGAIN)` until `send_packet(None)` / `send_frame(None)` marks the
//! flush, after which they return `AVERROR_EOF`.
//!
//! `null_encode` returns `0` and sets `*got_packet = 0`: the frame is
//! consumed and no packet is produced. [`NullEncoder::send_frame`] calls
//! [`null_encode`] for both a frame and the `None` flush signal, and
//! `receive_packet()` returns `AVERROR(EAGAIN)` / `AVERROR_EOF` like the
//! decoder.
//!
//! # Documented limits
//!
//! * C reads `avpkt->size` as `int`; the local `AVPacket::size()` returns
//!   `usize`, cast to `i32` in [`null_decode`].
//! * The local `AVCodec` has no `sample_fmts` field, so the upstream
//!   `CODEC_SAMPLEFMTS(...)` of the `anull` encoder is exported separately as
//!   [`ANULL_ENCODER_SAMPLE_FMTS`].
//! * `CodecRegistry::register_decoder` / `register_encoder` store only the
//!   trait-object factory; `avcodec_find_decoder` / `avcodec_find_encoder`
//!   build the handle from the codec descriptor table with `capabilities: 0`
//!   (`AVCodecHandle::from_decoder` / `from_encoder`). The constants above
//!   carry the real upstream capability bits, and [`NullDecoder`] /
//!   [`NullEncoder`] can also be used directly.
//! * The C codec callbacks ignore `avctx`, `frame` and `pkt`; the Rust
//!   functions keep those parameters for the exact C signature.
//!
//! # Traps
//!
//! * `null_decode()` returns the **packet size**, not `0`; for a zero-size
//!   packet the result is `0`, for a nonzero packet it is the size.
//! * Both callbacks always write `0` to `got_frame` / `got_packet`, even when
//!   the caller pre-set them to a nonzero value.
//! * The `anull` encoder lists `s64`/`s64p` between `s32p` and `flt`, in the
//!   exact upstream order of `CODEC_SAMPLEFMTS`.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use rustmpeg_util::{
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P,
    AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8P, AVFrame, AVPacket,
};

use crate::avcodec::{AVCodec, AVCodecContext, AVCodecInstance, AVCodecKind};
use crate::codec_id::{
    AV_CODEC_ID_ANULL, AV_CODEC_ID_VNULL, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use crate::codec_par::AVCodecParameters;
use crate::traits::{AVERROR_EAGAIN, CodecRegistry, Decoder, Encoder};
use rustmpeg_util::AVERROR_EOF;

/// `AV_CODEC_CAP_DR1` (`libavcodec/codec.h`).
pub const AV_CODEC_CAP_DR1: i64 = 1 << 1;
/// `AV_CODEC_CAP_PARAM_CHANGE` (`libavcodec/codec.h`).
pub const AV_CODEC_CAP_PARAM_CHANGE: i64 = 1 << 14;
/// `AV_CODEC_CAP_VARIABLE_FRAME_SIZE` (`libavcodec/codec.h`).
pub const AV_CODEC_CAP_VARIABLE_FRAME_SIZE: i64 = 1 << 16;

/// `ff_vnull_decoder` (`null.c`).
pub const FF_VNULL_DECODER: AVCodec = AVCodec {
    name: "vnull",
    long_name: "null video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VNULL,
    capabilities: AV_CODEC_CAP_DR1 as i32,
    kind: AVCodecKind::Decoder,
};

/// `ff_anull_decoder` (`null.c`).
pub const FF_ANULL_DECODER: AVCodec = AVCodec {
    name: "anull",
    long_name: "null audio",
    media_type: AVMEDIA_TYPE_AUDIO,
    id: AV_CODEC_ID_ANULL,
    capabilities: AV_CODEC_CAP_DR1 as i32,
    kind: AVCodecKind::Decoder,
};

/// `ff_vnull_encoder` (`null.c`).
pub const FF_VNULL_ENCODER: AVCodec = AVCodec {
    name: "vnull",
    long_name: "null video",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_VNULL,
    capabilities: AV_CODEC_CAP_PARAM_CHANGE as i32,
    kind: AVCodecKind::Encoder,
};

/// `ff_anull_encoder` (`null.c`).
pub const FF_ANULL_ENCODER: AVCodec = AVCodec {
    name: "anull",
    long_name: "null audio",
    media_type: AVMEDIA_TYPE_AUDIO,
    id: AV_CODEC_ID_ANULL,
    capabilities: AV_CODEC_CAP_VARIABLE_FRAME_SIZE as i32,
    kind: AVCodecKind::Encoder,
};

/// `CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8P, AV_SAMPLE_FMT_S16,
/// AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P,
/// AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_FLT,
/// AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP)` of the
/// `anull` encoder.
pub const ANULL_ENCODER_SAMPLE_FMTS: [i32; 12] = [
    AV_SAMPLE_FMT_U8,
    AV_SAMPLE_FMT_U8P,
    AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_S32P,
    AV_SAMPLE_FMT_S64,
    AV_SAMPLE_FMT_S64P,
    AV_SAMPLE_FMT_FLT,
    AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_DBL,
    AV_SAMPLE_FMT_DBLP,
];

/// `static int null_decode(AVCodecContext *avctx, AVFrame *frame,
/// int *got_frame, AVPacket *avpkt)`.
///
/// Consumes the packet without producing a frame: writes `0` to `got_frame`
/// and returns `avpkt->size`.
pub fn null_decode(
    _avctx: &mut AVCodecContext,
    _frame: &mut AVFrame,
    got_frame: &mut i32,
    avpkt: &AVPacket,
) -> i32 {
    *got_frame = 0;
    avpkt.size() as i32
}

/// `static int null_encode(AVCodecContext *avctx, AVPacket *pkt,
/// const AVFrame *frame, int *got_packet)`.
///
/// Consumes the frame (or the `None` flush frame) without producing a
/// packet: writes `0` to `got_packet` and returns `0`.
pub fn null_encode(
    _avctx: &mut AVCodecContext,
    _pkt: &mut AVPacket,
    _frame: Option<&AVFrame>,
    got_packet: &mut i32,
) -> i32 {
    *got_packet = 0;
    0
}

/// Local [`Decoder`] implementation of the null decoder (`vnull`/`anull`).
pub struct NullDecoder {
    avctx: AVCodecContext,
    id: i32,
    flushed: bool,
}

impl NullDecoder {
    /// Create a null decoder for `AV_CODEC_ID_VNULL` or `AV_CODEC_ID_ANULL`.
    #[must_use]
    pub fn new(id: i32) -> Self {
        let mut avctx = crate::avcodec::avcodec_alloc_context3(None);
        avctx.codec_id = id;
        avctx.codec_type = if id == AV_CODEC_ID_ANULL {
            AVMEDIA_TYPE_AUDIO
        } else {
            AVMEDIA_TYPE_VIDEO
        };
        Self {
            avctx,
            id,
            flushed: false,
        }
    }
}

impl Decoder for NullDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(avpkt) => {
                let mut frame = AVFrame::new();
                let mut got_frame: i32 = 0;
                let ret = null_decode(&mut self.avctx, &mut frame, &mut got_frame, avpkt);
                if ret < 0 { Err(ret) } else { Ok(()) }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        Err(if self.flushed {
            AVERROR_EOF
        } else {
            AVERROR_EAGAIN
        })
    }

    fn flush(&mut self) {
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.id
    }

    fn name(&self) -> &'static str {
        if self.id == AV_CODEC_ID_ANULL {
            "anull"
        } else {
            "vnull"
        }
    }
}

/// Local [`Encoder`] implementation of the null encoder (`vnull`/`anull`).
pub struct NullEncoder {
    avctx: AVCodecContext,
    id: i32,
    flushed: bool,
}

impl NullEncoder {
    /// Create a null encoder for `AV_CODEC_ID_VNULL` or `AV_CODEC_ID_ANULL`.
    #[must_use]
    pub fn new(id: i32) -> Self {
        let mut avctx = crate::avcodec::avcodec_alloc_context3(None);
        avctx.codec_id = id;
        avctx.codec_type = if id == AV_CODEC_ID_ANULL {
            AVMEDIA_TYPE_AUDIO
        } else {
            AVMEDIA_TYPE_VIDEO
        };
        Self {
            avctx,
            id,
            flushed: false,
        }
    }
}

impl Encoder for NullEncoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        let mut pkt = AVPacket::default();
        let mut got_packet: i32 = 0;
        let ret = null_encode(&mut self.avctx, &mut pkt, frame, &mut got_packet);
        if frame.is_none() {
            self.flushed = true;
        }
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        Err(if self.flushed {
            AVERROR_EOF
        } else {
            AVERROR_EAGAIN
        })
    }

    fn flush(&mut self) {
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.id
    }

    fn name(&self) -> &'static str {
        if self.id == AV_CODEC_ID_ANULL {
            "anull"
        } else {
            "vnull"
        }
    }
}

/// Factory for the `vnull` decoder.
#[must_use]
pub fn new_vnull_decoder() -> Box<dyn Decoder + Send> {
    Box::new(NullDecoder::new(AV_CODEC_ID_VNULL))
}

/// Factory for the `anull` decoder.
#[must_use]
pub fn new_anull_decoder() -> Box<dyn Decoder + Send> {
    Box::new(NullDecoder::new(AV_CODEC_ID_ANULL))
}

/// Factory for the `vnull` encoder.
#[must_use]
pub fn new_vnull_encoder() -> Box<dyn Encoder + Send> {
    Box::new(NullEncoder::new(AV_CODEC_ID_VNULL))
}

/// Factory for the `anull` encoder.
#[must_use]
pub fn new_anull_encoder() -> Box<dyn Encoder + Send> {
    Box::new(NullEncoder::new(AV_CODEC_ID_ANULL))
}

/// Handle with the upstream descriptor (including capability bits) for a null
/// decoder.
#[must_use]
pub fn null_decoder_handle(codec: AVCodec) -> crate::avcodec::AVCodecHandle {
    crate::avcodec::AVCodecHandle {
        codec,
        instance: AVCodecInstance::Decoder(Box::new(NullDecoder::new(codec.id))),
    }
}

/// Handle with the upstream descriptor (including capability bits) for a null
/// encoder.
#[must_use]
pub fn null_encoder_handle(codec: AVCodec) -> crate::avcodec::AVCodecHandle {
    crate::avcodec::AVCodecHandle {
        codec,
        instance: AVCodecInstance::Encoder(Box::new(NullEncoder::new(codec.id))),
    }
}

/// Register the four null codecs (`vnull` and `anull`, decoder and encoder)
/// on `registry`.
pub fn register_null_codecs(registry: &mut CodecRegistry) {
    registry.register_decoder(AV_CODEC_ID_VNULL, new_vnull_decoder);
    registry.register_decoder(AV_CODEC_ID_ANULL, new_anull_decoder);
    registry.register_encoder(AV_CODEC_ID_VNULL, new_vnull_encoder);
    registry.register_encoder(AV_CODEC_ID_ANULL, new_anull_encoder);
}
