//! Null video codecs - literal port of `libavcodec/null.c` (FFmpeg
//! release/9.1): `ff_vnull_decoder` (`null_decode`) and `ff_vnull_encoder`
//! (`null_encode`).
//!
//! `null_decode` consumes the whole packet and never produces a frame
//! (`*got_frame = 0; return avpkt->size;`). `null_encode` never produces a
//! packet (`*got_packet = 0; return 0;`). The video half of `null.c` is
//! ported; the audio `anull` codecs are outside this crate.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VNULL;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `null_decode` (libavcodec/null.c). Returns the number of bytes consumed
/// and never sets `got_frame`.
pub fn null_decode(packet: &AVPacket) -> (i32, bool) {
    (packet.data().len() as i32, false)
}

/// `null_encode` (libavcodec/null.c). Never produces a packet.
pub fn null_encode() -> (i32, bool) {
    (0, false)
}

/// `ff_vnull_decoder` (`AV_CODEC_ID_VNULL`).
#[derive(Debug, Default)]
pub struct NullDecoder {
    flushed: bool,
    opened: bool,
}

impl NullDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for NullDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let (_consumed, got_frame) = null_decode(pkt);
                debug_assert!(!got_frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VNULL
    }

    fn name(&self) -> &'static str {
        "vnull"
    }
}

/// `ff_vnull_encoder` (`AV_CODEC_ID_VNULL`).
#[derive(Debug, Default)]
pub struct NullEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl NullEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Encoder for NullEncoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(_) => {
                let (_ret, got_packet) = null_encode();
                debug_assert!(!got_packet);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            Ok(p)
        } else if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VNULL
    }

    fn name(&self) -> &'static str {
        "vnull"
    }
}
