//! Opus parser — literal port of `libavcodec/opus/parser.c` (release/9.1).
//!
//! Determines the duration of each Opus packet and handles the Opus-in-MPEG-TS
//! framing (`0x7fe0` header + length + optional trim/extension fields) with
//! [`ff_combine_frame`] buffering. The parser is implemented as a
//! [`ParserImpl`] so that it runs through the shared `av_parser_parse2`
//! framework in `rustmpeg-codec-core`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use crate::opus_parse::{
    ff_opus_parse_extradata, ff_opus_parse_packet, OpusPacket, OpusParseContext,
};
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_OPUS;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::mathematics::av_rescale;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

/// `OPUS_TIMESTAMP_RATE` (`libavcodec/opus/opus.h`).
pub const OPUS_TIMESTAMP_RATE: i32 = 48000;
/// `OPUS_TS_HEADER`.
pub const OPUS_TS_HEADER: u16 = 0x7FE0;
/// `OPUS_TS_MASK`.
pub const OPUS_TS_MASK: u16 = 0xFFE0;
/// `OpusParserContext` (`opus/parser.c`).
pub struct OpusParser {
    pc: ParseContext,
    ctx: OpusParseContext,
    pkt: OpusPacket,
    extradata_parsed: bool,
    ts_framing: bool,
}

impl Default for OpusParser {
    fn default() -> Self {
        Self::new()
    }
}

impl OpusParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            ctx: OpusParseContext::default(),
            pkt: OpusPacket::default(),
            extradata_parsed: false,
            ts_framing: false,
        }
    }

    /// The `ff_opus_parser` parser descriptor.
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_OPUS], "opus", || Box::new(Self::new()))
    }

    /// Parse context for `ff_opus_parse_packet` (`s->ctx.nb_streams > 1`).
    #[must_use]
    pub fn nb_streams(&self) -> i32 {
        self.ctx.nb_streams
    }

    /// Whether MPEG-TS framing was detected.
    #[must_use]
    pub fn ts_framing(&self) -> bool {
        self.ts_framing
    }

    /// `parse_opus_ts_header()`: returns `(payload offset from start, payload
    /// length)` or `None` on a truncated header.
    fn parse_opus_ts_header(start: &[u8], buf_len: i32) -> Option<(usize, i32)> {
        let body = start.get(1..).map_or(&[][..], |b| b);
        let logical_len = buf_len.max(0) as usize;
        let mut pos = 0usize;

        let peek = |pos: usize| -> u8 {
            if pos < logical_len {
                body.get(pos).copied().unwrap_or(0)
            } else {
                0
            }
        };
        let get_byte = |pos: &mut usize| -> u8 {
            let b = peek(*pos);
            if *pos < logical_len {
                *pos += 1;
            }
            b
        };

        let flags = get_byte(&mut pos);
        let start_trim_flag = (flags >> 4) & 1;
        let end_trim_flag = (flags >> 3) & 1;
        let control_extension_flag = (flags >> 2) & 1;

        let mut payload_len_tmp: u64 = 0;
        while peek(pos) == 0xff {
            payload_len_tmp += u64::from(get_byte(&mut pos));
        }
        payload_len_tmp += u64::from(get_byte(&mut pos));

        if start_trim_flag != 0 {
            pos = (pos + 2).min(logical_len);
        }
        if end_trim_flag != 0 {
            pos = (pos + 2).min(logical_len);
        }
        if control_extension_flag != 0 {
            let control_extension_length = get_byte(&mut pos);
            pos = (pos + usize::from(control_extension_length)).min(logical_len);
        }

        if (pos as u64) + payload_len_tmp > logical_len as u64 {
            return None;
        }

        Some((1 + pos, payload_len_tmp as i32))
    }

    /// `set_frame_duration()`.
    fn set_frame_duration(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &AVCodecContext,
        buf: &[u8],
    ) -> Result<(), i32> {
        if ff_opus_parse_packet(&mut self.pkt, buf, self.ctx.nb_streams > 1).is_err() {
            return Err(AVERROR_INVALIDDATA);
        }
        s.duration = av_rescale(
            i64::from(self.pkt.frame_count) * i64::from(self.pkt.frame_duration),
            i64::from(avctx.sample_rate()),
            i64::from(OPUS_TIMESTAMP_RATE),
        ) as i32;
        Ok(())
    }

    /// `opus_find_frame_end()`: returns `(next, header_len)`.
    fn find_frame_end(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, i32), i32> {
        let buf_size = buf.len() as i32;
        let mut header_len = 0i32;
        if buf_size == 0 {
            return Ok((0, header_len));
        }

        let mut start_found = self.pc.frame_start_found;
        let mut state = self.pc.state;
        let mut i = 0usize;
        let mut payload_len = 0i32;
        let mut payload_off = 0usize;

        // Check if we're using Opus in MPEG-TS framing
        if !self.ts_framing && buf_size > 2 {
            let hdr = u16::from_be_bytes([buf[0], buf[1]]);
            if (hdr & OPUS_TS_MASK) == OPUS_TS_HEADER {
                self.ts_framing = true;
            }
        }

        if self.ts_framing && start_found == 0 {
            while i < (buf_size as usize).saturating_sub(2) {
                state = (state << 8) | u32::from(buf[i]);
                if (state as u16 & OPUS_TS_MASK) == OPUS_TS_HEADER {
                    let payload = buf;
                    match Self::parse_opus_ts_header(payload, buf_size - i as i32) {
                        None => {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        Some((off, len)) => {
                            payload_off = off;
                            payload_len = len;
                            header_len = off as i32;
                            start_found = 1;
                            break;
                        }
                    }
                }
                i += 1;
            }
        }

        if !self.ts_framing {
            payload_len = buf_size;
            payload_off = 0;
        }

        if payload_len <= buf_size && (!self.ts_framing || start_found != 0) {
            let payload = buf.get(payload_off..).unwrap_or(&[]);
            let payload_slice = payload
                .get(..payload_len.max(0) as usize)
                .unwrap_or(payload);
            if self.set_frame_duration(s, avctx, payload_slice).is_err() {
                self.pc.frame_start_found = 0;
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if self.ts_framing {
            if start_found != 0 && payload_len + header_len <= buf_size {
                self.pc.frame_start_found = 0;
                self.pc.state = u32::MAX; // -1
                return Ok((payload_len + header_len, header_len));
            }
            self.pc.frame_start_found = start_found;
            self.pc.state = state;
            return Ok((END_NOT_FOUND, header_len));
        }

        Ok((buf_size, header_len))
    }
}

impl ParserImpl for OpusParser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        if avctx.sample_rate() == 0 {
            avctx.set_sample_rate(48000);
        }

        if !avctx.extradata().is_empty() && !self.extradata_parsed {
            let extra = avctx.extradata();
            match ff_opus_parse_extradata(
                Some(extra),
                avctx.ch_layout().nb_channels,
                &mut self.ctx,
            ) {
                Ok(info) => {
                    avctx.set_ch_layout(&info.layout);
                    self.ctx.channel_maps.clear();
                    self.extradata_parsed = true;
                }
                Err(_) => {
                    return Ok((buf.len() as i32, None));
                }
            }
        }

        let next: i32;
        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf.len() as i32;
            if !buf.is_empty() && self.set_frame_duration(s, avctx, buf).is_err() {
                return Ok((buf.len() as i32, None));
            }
            let pkt = if buf.is_empty() {
                None
            } else {
                Some(AVPacket::new(buf))
            };
            return Ok((next, pkt));
        }

        let (next, header_len) = match self.find_frame_end(s, avctx, buf) {
            Ok(v) => v,
            Err(_) => {
                return Ok((buf.len() as i32, None));
            }
        };

        let full: Option<Vec<u8>> = if self.ts_framing && next != AVERROR_INVALIDDATA {
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((ret, frame)) => {
                    if ret < 0 {
                        return Ok((buf.len() as i32, None));
                    }
                    frame
                }
                Err(_) => {
                    return Ok((buf.len() as i32, None));
                }
            }
        } else {
            Some(buf.to_vec())
        };

        if next == AVERROR_INVALIDDATA {
            return Ok((buf.len() as i32, None));
        }

        let full = full.unwrap_or_default();
        let hlen = header_len.max(0) as usize;
        let payload = full.get(hlen..).unwrap_or(&[]);
        let pkt = if payload.is_empty() {
            None
        } else {
            Some(AVPacket::new(payload))
        };
        Ok((next, pkt))
    }

    fn close(&mut self) {
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_OPUS
    }
}
