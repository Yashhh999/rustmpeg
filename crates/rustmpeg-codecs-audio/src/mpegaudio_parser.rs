//! MPEG Audio (MP1 / MP2 / MP3 / MP3ADU) parser — literal port of
//! `libavcodec/mpegaudio_parser.c` (release/9.1; the file was renamed from
//! `mp3_parser.c`) together with `ff_mpa_decode_header()` /
//! `ff_mpa_check_header()` from `libavcodec/mpegaudiodecheader.{c,h}`.
//!
//! The parser scans for MPEG audio sync words, validates each 4-byte header
//! with `ff_mpa_decode_header()`, accumulates frame bytes in a
//! [`ParseContext`] (so frames split across calls are reassembled), and
//! publishes the sample rate, channel layout, codec id, average bit rate and
//! per-frame duration (384/1152/576 samples) on the parser/codec contexts.
//!
//! Two upstream quirks are preserved:
//! * `header_count` is reset to `-2` when a sync word fails to parse after
//!   the first 4 bytes, and to `-3` when a valid header differs from the
//!   previous one in the version/layer/sample-rate bits; the bit rate is only
//!   averaged once `header_count > header_threshold`.
//! * On the EOF flush call, a trailing ID3v1 (`TAG`) or APE (`APETAGEX`)
//!   footer is dropped instead of being returned as a frame.
//!
//! `ff_mpegaudio_decode_header()` itself is reused from [`crate::mp3`]
//! (`decode_header`), the crate's literal port of the same upstream function;
//! [`ff_mpa_decode_header`] below is the thin wrapper from
//! `mpegaudiodecheader.c`.
//!
//! Limits: `AV_CODEC_ID_MP3ADU` hits the upstream
//! `avpriv_report_missing_feature()` early-return (the C parser never
//! implements MP3ADU splitting); the parser is ported as-is.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    non_upper_case_globals // ID3v1_TAG_SIZE keeps the C (libavformat/id3v1.h) spelling
)]

use crate::mp3::{decode_header, MpaHeader};
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MP1, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3, AV_CODEC_ID_MP3ADU, AV_CODEC_ID_NONE,
};
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl, END_NOT_FOUND,
    PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::frame::{AVChannelLayout, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC};
use rustmpeg_util::log::avpriv_report_missing_feature;
use rustmpeg_util::AVPacket;

/// `MPA_HEADER_SIZE` (`mpegaudio_parser.c`).
const MPA_HEADER_SIZE: i32 = 4;

/// `SAME_HEADER_MASK`: header + layer + frequency + lsf/mpeg25 bits.
const SAME_HEADER_MASK: u32 = 0xffe00000 | (3 << 17) | (3 << 10) | (3 << 19);

/// `ID3v1_TAG_SIZE` (`libavformat/id3v1.h`).
const ID3v1_TAG_SIZE: usize = 128;

/// `APE_TAG_FOOTER_BYTES` (`libavformat/apetag.h`).
const APE_TAG_FOOTER_BYTES: usize = 32;

/// `APE_TAG_PREAMBLE` (`libavformat/apetag.h`).
const APE_TAG_PREAMBLE: &[u8; 8] = b"APETAGEX";

/// `av_channel_layout_default()` (`libavutil/channel_layout.c`) for the
/// channel counts an MPEG audio header can carry. The C function walks the
/// `channel_layout_map[]` table; for 1/2 channels that is mono/stereo, and
/// any other count falls back to `AV_CHANNEL_ORDER_UNSPEC` (the C function
/// leaves the layout untouched for `nb_channels <= 0`).
fn av_channel_layout_default(nb_channels: i32) -> AVChannelLayout {
    if nb_channels <= 0 {
        return AVChannelLayout::default();
    }
    let mask = match nb_channels {
        1 => 0x4, // AV_CH_LAYOUT_MONO
        2 => 0x3, // AV_CH_LAYOUT_STEREO
        _ => 0,
    };
    if mask != 0 {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels,
            mask,
            map: Vec::new(),
        }
    } else {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels,
            mask: 0,
            map: Vec::new(),
        }
    }
}

/// `MpegAudioParseContext` (`mpegaudio_parser.c`).
#[derive(Debug)]
pub struct MpegAudioParser {
    pc: ParseContext,
    /// `s->frame_size`: bytes of the current frame still to consume.
    frame_size: i32,
    /// `s->header`: last valid header.
    header: u32,
    /// `s->header_count`: consecutive-header counter (negative = resync).
    header_count: i32,
    /// `s->no_bitrate`: bit rate already averaged once.
    no_bitrate: i32,
}

impl Default for MpegAudioParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegAudioParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            frame_size: 0,
            header: 0,
            header_count: 0,
            no_bitrate: 0,
        }
    }

    /// The `ff_mpegaudio_parser` descriptor (`PARSER_CODEC_LIST(MP1, MP2,
    /// MP3, MP3ADU)`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(
            &[
                AV_CODEC_ID_MP1,
                AV_CODEC_ID_MP2,
                AV_CODEC_ID_MP3,
                AV_CODEC_ID_MP3ADU,
            ],
            "mpegaudio",
            || Box::new(Self::new()),
        )
    }

    /// `s->header_count` (negative while resynchronizing).
    #[must_use]
    pub fn header_count(&self) -> i32 {
        self.header_count
    }

    /// `s->no_bitrate`.
    #[must_use]
    pub fn no_bitrate(&self) -> i32 {
        self.no_bitrate
    }
}

/// `ff_mpa_check_header()` (`mpegaudiodecheader.h`): fast header check for
/// resync. Returns 0 when the 32-bit word can be an MPEG audio header, -1
/// otherwise.
#[must_use]
pub fn ff_mpa_check_header(header: u32) -> i32 {
    // header
    if header & 0xffe00000 != 0xffe00000 {
        return -1;
    }
    // version check
    if header & (3 << 19) == 1 << 19 {
        return -1;
    }
    // layer check
    if header & (3 << 17) == 0 {
        return -1;
    }
    // bit rate
    if header & (0xf << 12) == 0xf << 12 {
        return -1;
    }
    // frequency
    if header & (3 << 10) == 3 << 10 {
        return -1;
    }
    0
}

/// `ff_mpa_decode_header()` (`mpegaudiodecheader.c`): decode a 32-bit MPEG
/// audio header into its sample rate / channel count / sample frame size /
/// bit rate / codec id. Returns the coded frame size in bytes, or -1 when
/// the header is invalid or free-format (the caller must then compute the
/// frame size externally).
pub fn ff_mpa_decode_header(
    head: u32,
    sample_rate: &mut i32,
    channels: &mut i32,
    frame_size: &mut i32,
    bit_rate: &mut i32,
    codec_id: &mut i32,
) -> i32 {
    let mut hdr = MpaHeader::default();

    // ff_mpegaudio_decode_header() returns 1 for free format and < 0 for a
    // bad header; both map to -1 here.
    if decode_header(&mut hdr, head).is_err() {
        return -1;
    }

    match hdr.layer {
        1 => {
            *codec_id = AV_CODEC_ID_MP1;
            *frame_size = 384;
        }
        2 => {
            *codec_id = AV_CODEC_ID_MP2;
            *frame_size = 1152;
        }
        _ => {
            if *codec_id != AV_CODEC_ID_MP3ADU {
                *codec_id = AV_CODEC_ID_MP3;
            }
            *frame_size = if hdr.lsf != 0 { 576 } else { 1152 };
        }
    }

    *sample_rate = hdr.sample_rate;
    *channels = hdr.nb_channels;
    *bit_rate = hdr.bit_rate;
    hdr.frame_size
}

impl ParserImpl for MpegAudioParser {
    #[allow(clippy::too_many_lines)]
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let mut state = self.pc.state;
        let mut next = END_NOT_FOUND;
        let flush = buf.is_empty();
        let buf_size = buf.len() as i32;
        let mut i = 0usize;

        while i < buf.len() {
            if self.frame_size != 0 {
                let inc = (buf_size - i as i32).min(self.frame_size);
                i += inc as usize;
                self.frame_size -= inc;
                state = 0;

                if self.frame_size == 0 {
                    next = i as i32;
                    break;
                }
            } else {
                while i < buf.len() {
                    let mut codec_id = avctx.codec_id;
                    let mut sr = 0i32;
                    let mut channels = 0i32;
                    let mut frame_size = 0i32;
                    let mut bit_rate = 0i32;

                    state = (state << 8) + u32::from(buf[i]);
                    i += 1;

                    let ret = ff_mpa_decode_header(
                        state,
                        &mut sr,
                        &mut channels,
                        &mut frame_size,
                        &mut bit_rate,
                        &mut codec_id,
                    );
                    if ret < 4 {
                        if i > MPA_HEADER_SIZE as usize {
                            self.header_count = -2;
                        }
                    } else {
                        let header_threshold = i32::from(
                            avctx.codec_id != AV_CODEC_ID_NONE && avctx.codec_id != codec_id,
                        );
                        if (state & SAME_HEADER_MASK) != (self.header & SAME_HEADER_MASK)
                            && self.header != 0
                        {
                            self.header_count = -3;
                        }
                        self.header = state;
                        self.header_count += 1;
                        self.frame_size = ret - MPA_HEADER_SIZE;

                        if self.header_count > header_threshold {
                            avctx.set_sample_rate(sr);
                            avctx.set_ch_layout(&av_channel_layout_default(channels));
                            s.duration = frame_size;
                            avctx.codec_id = codec_id;
                            if self.no_bitrate != 0 || avctx.bit_rate() == 0 {
                                self.no_bitrate = 1;
                                avctx.set_bit_rate(
                                    avctx.bit_rate()
                                        + (i64::from(bit_rate) - avctx.bit_rate())
                                            / i64::from(self.header_count - header_threshold),
                                );
                            }
                        }

                        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
                            self.frame_size = 0;
                            next = buf_size;
                        } else if codec_id == AV_CODEC_ID_MP3ADU {
                            avpriv_report_missing_feature(None, "MP3ADU full parser");
                            // parsers must not return error codes
                            return Ok((buf_size, None));
                        }
                        break;
                    }
                }
            }
        }

        self.pc.state = state;
        let frame = match ff_combine_frame(&mut self.pc, next, buf) {
            // C: ff_combine_frame() < 0 -> *poutbuf = NULL, return buf_size.
            Ok((-1, _)) => return Ok((buf_size, None)),
            Ok((0, frame)) => frame,
            Ok(_) => return Ok((buf_size, None)),
            Err(_) => return Ok((buf_size, None)),
        };
        // ff_combine_frame() always yields Some on the frame-ready path; the
        // C *poutbuf then points at the (possibly empty) frame.
        let frame = frame.unwrap_or_default();

        if flush && frame.len() >= ID3v1_TAG_SIZE && frame[..3] == *b"TAG" {
            return Ok((next, None));
        }

        if flush && frame.len() >= APE_TAG_FOOTER_BYTES && frame[..8] == *APE_TAG_PREAMBLE {
            return Ok((next, None));
        }

        // av_parser_parse2() only delivers non-empty packets (C checks
        // *poutbuf_size), so an empty frame is reported as no packet.
        let pkt = if frame.is_empty() {
            None
        } else {
            Some(AVPacket::new(&frame))
        };
        Ok((next, pkt))
    }

    fn close(&mut self) {
        // ff_parse_close(): drop the ParseContext buffer.
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        // The C parser serves four codec ids; MP3 is the primary one.
        AV_CODEC_ID_MP3
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MP3ADU;
    use rustmpeg_codec_core::parser::ParserRegistry;

    fn decode(head: u32) -> (i32, i32, i32, i32, i32, i32) {
        let mut sr = 0;
        let mut ch = 0;
        let mut fs = 0;
        let mut br = 0;
        let mut cid = AV_CODEC_ID_NONE;
        let n = ff_mpa_decode_header(head, &mut sr, &mut ch, &mut fs, &mut br, &mut cid);
        (n, sr, ch, fs, br, cid)
    }

    #[test]
    fn check_header_accepts_rejects() {
        // Valid: MPEG1 L3/L2/L1, MPEG2 L3/L2/L1 (sync + version + layer bits).
        assert_eq!(ff_mpa_check_header(0xFFFB_9000), 0); // MPEG1 L3
        assert_eq!(ff_mpa_check_header(0xFFFD_9000), 0); // MPEG1 L2
        assert_eq!(ff_mpa_check_header(0xFFFE_9000), 0); // MPEG1 L1
        assert_eq!(ff_mpa_check_header(0xFFF3_9000), 0); // MPEG2 L3
        assert_eq!(ff_mpa_check_header(0xFFF5_9000), 0); // MPEG2 L2
        assert_eq!(ff_mpa_check_header(0xFFF7_9000), 0); // MPEG2 L1
        // Invalid: no sync, reserved version (01), layer 00, bitrate 1111,
        // frequency 11.
        assert_ne!(ff_mpa_check_header(0x0000_0000), 0);
        assert_ne!(ff_mpa_check_header(0xFFEF_9000), 0); // version 01
        assert_ne!(ff_mpa_check_header(0xFFE0_9000), 0); // layer 00
        assert_ne!(ff_mpa_check_header(0xFFFF_F000), 0); // bitrate 1111
        assert_ne!(ff_mpa_check_header(0xFFFB_9C00), 0); // frequency 11
    }

    #[test]
    fn decode_header_fields() {
        // 0xFFFB9000: MPEG1 Layer III, 128 kbps, 44100 Hz, stereo.
        let (n, sr, ch, fs, br, cid) = decode(0xFFFB_9000);
        assert_eq!((n, sr, ch, fs, br, cid), (417, 44100, 2, 1152, 128_000, AV_CODEC_ID_MP3));

        // 0xFFFE9000: MPEG1 Layer I, 288 kbps, 44100 Hz -> 312 bytes, 384 samples.
        let (n, sr, ch, fs, br, cid) = decode(0xFFFE_9000);
        assert_eq!((n, sr, ch, fs, br, cid), (312, 44100, 2, 384, 288_000, AV_CODEC_ID_MP1));

        // 0xFFFD9000: MPEG1 Layer II, 160 kbps, 44100 Hz -> 522 bytes, 1152 samples.
        let (n, sr, ch, fs, br, cid) = decode(0xFFFD_9000);
        assert_eq!((n, sr, ch, fs, br, cid), (522, 44100, 2, 1152, 160_000, AV_CODEC_ID_MP2));

        // 0xFFF39000: MPEG2 Layer III, 80 kbps, 22050 Hz -> 261 bytes, 576 samples.
        let (n, sr, ch, fs, br, cid) = decode(0xFFF3_9000);
        assert_eq!((n, sr, ch, fs, br, cid), (261, 22050, 2, 576, 80_000, AV_CODEC_ID_MP3));

        // 0xFFF59000: MPEG2 Layer II, 80 kbps, 22050 Hz -> 522 bytes, 1152 samples
        // (Layer II frame size does not shift the sample rate by lsf).
        let (n, sr, ch, fs, br, cid) = decode(0xFFF5_9000);
        assert_eq!((n, sr, ch, fs, br, cid), (522, 22050, 2, 1152, 80_000, AV_CODEC_ID_MP2));

        // Free format (bitrate index 0) and invalid (layer 00) -> -1.
        assert_eq!(decode(0xFFFB_0000).0, -1);
        assert_eq!(decode(0xFFE0_9000).0, -1);
    }

    #[test]
    fn mp3adu_early_return() {
        let mut p = MpegAudioParser::new();
        let mut s = AVCodecParserContext::new(MpegAudioParser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_MP3ADU;
        let data = [0xFFu8, 0xFB, 0x90, 0x00];
        let (index, pkt) = p.parse(&mut s, &mut avctx, &data).expect("mp3adu parse");
        assert_eq!(index, 4);
        assert!(pkt.is_none());
    }

    #[test]
    fn descriptor_covers_four_codecs() {
        let d = MpegAudioParser::descriptor();
        assert_eq!(
            d.codec_ids,
            [AV_CODEC_ID_MP1, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3, AV_CODEC_ID_MP3ADU, 0, 0, 0]
        );
        let mut reg = ParserRegistry::new();
        reg.register(d);
        for cid in [AV_CODEC_ID_MP1, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3, AV_CODEC_ID_MP3ADU] {
            assert!(rustmpeg_codec_core::parser::av_parser_init(&reg, cid).is_some());
        }
    }
}
