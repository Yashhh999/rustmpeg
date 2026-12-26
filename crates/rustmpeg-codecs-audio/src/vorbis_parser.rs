//! Vorbis audio parser — literal port of `libavcodec/vorbis_parser.c`
//! (release/9.1) plus the `AVVorbisParseContext` of
//! `vorbis_parser_internal.h`.
//!
//! The Vorbis parser does not split or combine packets: it only determines
//! the duration (in samples) of each packet from the mode/blocksize flags,
//! using the identification + setup headers in the codec extradata. The
//! public `av_vorbis_parse_*` API is ported verbatim; the `ff_vorbis_parser`
//! codec parser (`vorbis_parse`) is the [`ParserImpl`] implementation used by
//! `av_parser_parse2`.
//!
//! `avpriv_split_xiph_headers()` (`xiph.c`) is shared with the Vorbis
//! decoder via [`crate::vorbis::split_xiph_headers`] (with
//! `first_header_size = 30`, the Vorbis identification header size).
//!
//! Limits: the C `s->class` (AVClass) pointer is not modelled; the
//! `av_vorbis_parse_free()` destructor is a no-op (Rust drops the context).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use crate::vorbis::split_xiph_headers;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VORBIS;
use rustmpeg_codec_core::parser::{AVCodecParser, AVCodecParserContext, ParserImpl};
use rustmpeg_util::log::avpriv_request_sample;
use rustmpeg_util::{av_log, AVPacket, AVERROR_INVALIDDATA, AV_LOG_ERROR, AV_LOG_VERBOSE};

/// `VORBIS_FLAG_HEADER` (`vorbis_parser.h`).
pub const VORBIS_FLAG_HEADER: i32 = 0x00000001;
/// `VORBIS_FLAG_COMMENT` (`vorbis_parser.h`).
pub const VORBIS_FLAG_COMMENT: i32 = 0x00000002;
/// `VORBIS_FLAG_SETUP` (`vorbis_parser.h`).
pub const VORBIS_FLAG_SETUP: i32 = 0x00000004;

/// `av_log2()` (`libavutil/common.h`): floor(log2(v)), 0 for v == 0.
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// `AVVorbisParseContext` (`vorbis_parser_internal.h`).
#[derive(Debug)]
pub struct VorbisParser {
    /// `extradata_parsed`: we have attempted to parse extradata.
    extradata_parsed: i32,
    /// `valid_extradata`: extradata is valid, so we can calculate duration.
    valid_extradata: i32,
    /// `blocksize[2]`: short and long window sizes.
    blocksize: [i32; 2],
    /// `previous_blocksize`.
    previous_blocksize: i32,
    /// `mode_blocksize[64]`: window size mapping for each mode.
    mode_blocksize: [i32; 64],
    /// `mode_count`.
    mode_count: i32,
    /// `mode_mask`: bitmask used to get the mode in each packet.
    mode_mask: i32,
    /// `prev_mask`: bitmask used to get the previous mode flag in each packet.
    prev_mask: i32,
}

impl Default for VorbisParser {
    fn default() -> Self {
        Self::new()
    }
}

impl VorbisParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            extradata_parsed: 0,
            valid_extradata: 0,
            blocksize: [0; 2],
            previous_blocksize: 0,
            mode_blocksize: [0; 64],
            mode_count: 0,
            mode_mask: 0,
            prev_mask: 0,
        }
    }

    /// The `ff_vorbis_parser` descriptor.
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_VORBIS], "vorbis", || Box::new(Self::new()))
    }

    /// `parse_id_header()`.
    fn parse_id_header(&mut self, buf: &[u8], buf_size: i32) -> i32 {
        // Id header should be 30 bytes
        if buf_size < 30 {
            av_log(None, AV_LOG_ERROR, "Id header is too short\n");
            return AVERROR_INVALIDDATA;
        }

        // make sure this is the Id header
        if buf[0] != 1 {
            av_log(None, AV_LOG_ERROR, "Wrong packet type in Id header\n");
            return AVERROR_INVALIDDATA;
        }

        // check for header signature
        if buf.get(1..7) != Some(b"vorbis".as_slice()) {
            av_log(None, AV_LOG_ERROR, "Invalid packet signature in Id header\n");
            return AVERROR_INVALIDDATA;
        }

        if buf[29] & 0x1 == 0 {
            av_log(None, AV_LOG_ERROR, "Invalid framing bit in Id header\n");
            return AVERROR_INVALIDDATA;
        }

        self.blocksize[0] = 1 << (buf[28] & 0xF);
        self.blocksize[1] = 1 << (buf[28] >> 4);

        0
    }

    /// `parse_setup_header()`.
    fn parse_setup_header(&mut self, buf: &[u8], buf_size: i32) -> i32 {
        let mut ret = 0i32;

        // avoid overread
        if buf_size < 7 {
            av_log(None, AV_LOG_ERROR, "Setup header is too short\n");
            return AVERROR_INVALIDDATA;
        }

        // make sure this is the Setup header
        if buf[0] != 5 {
            av_log(None, AV_LOG_ERROR, "Wrong packet type in Setup header\n");
            return AVERROR_INVALIDDATA;
        }

        // check for header signature
        if buf.get(1..7) != Some(b"vorbis".as_slice()) {
            av_log(None, AV_LOG_ERROR, "Invalid packet signature in Setup header\n");
            return AVERROR_INVALIDDATA;
        }

        // reverse bytes so we can easily read backwards with get_bits()
        let rev_buf: Vec<u8> = buf[..buf_size as usize].iter().rev().copied().collect();
        let mut gb = GetBitContext::init_get_bits(&rev_buf);

        let mut got_framing_bit = 0i32;
        while gb.bits_left() > 97 {
            if gb.get_bits1() != 0 {
                got_framing_bit = gb.get_bits_count();
                break;
            }
        }
        if got_framing_bit == 0 {
            av_log(None, AV_LOG_ERROR, "Invalid Setup header\n");
            ret = AVERROR_INVALIDDATA;
            return ret;
        }

        // Now we search backwards to find possible valid mode counts. This is
        // not fool-proof because we could have false positive matches and read
        // too far, but there isn't really any way to be sure without parsing
        // through all the many variable-sized fields before the modes. This
        // approach seems to work well in testing, and it is similar to how it
        // is handled in liboggz.
        let mut mode_count = 0i32;
        let mut got_mode_header = false;
        let mut last_mode_count = 0i32;
        while gb.bits_left() >= 97 {
            if gb.get_bits(8) > 63 || gb.get_bits(16) != 0 || gb.get_bits(16) != 0 {
                break;
            }
            gb.skip_bits(1);
            mode_count += 1;
            if mode_count > 64 {
                break;
            }
            let mut gb0 = gb;
            if gb0.get_bits(6) as i32 + 1 == mode_count {
                got_mode_header = true;
                last_mode_count = mode_count;
            }
        }
        if !got_mode_header {
            av_log(None, AV_LOG_ERROR, "Invalid Setup header\n");
            ret = AVERROR_INVALIDDATA;
            return ret;
        }
        // All samples I've seen use <= 2 modes, so ask for a sample if we find
        // more than that, as it is most likely a false positive. If we get any
        // we may need to approach this the long way and parse the whole Setup
        // header, but I hope very much that it never comes to that.
        if last_mode_count > 2 {
            avpriv_request_sample(
                None,
                &format!(
                    "{last_mode_count} modes (either a false positive or a sample from an unknown encoder)"
                ),
            );
        }
        // We're limiting the mode count to 63 so that we know that the previous
        // block flag will be in the first packet byte.
        if last_mode_count > 63 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Unsupported mode count: {last_mode_count}\n"),
            );
            ret = AVERROR_INVALIDDATA;
            return ret;
        }
        self.mode_count = last_mode_count;
        let mode_count = last_mode_count;
        // Determine the number of bits required to code the mode and turn that
        // into a bitmask to directly access the mode from the first frame byte.
        self.mode_mask = ((1 << (av_log2((mode_count - 1) as u32) + 1)) - 1) << 1;
        // The previous window flag is the next bit after the mode
        self.prev_mask = (self.mode_mask | 0x1) + 1;

        gb = GetBitContext::init_get_bits(&rev_buf);
        gb.skip_bits_long(got_framing_bit);
        let mut i = mode_count - 1;
        while i >= 0 {
            gb.skip_bits_long(40);
            self.mode_blocksize[i as usize] = gb.get_bits1() as i32;
            i -= 1;
        }

        ret
    }

    /// `av_vorbis_parse_frame_flags()`: duration in samples, or
    /// `AVERROR_INVALIDDATA` for a bad packet. `flags` is the C `int *flags`
    /// (None = the C NULL, which makes special packets invalid).
    pub fn av_vorbis_parse_frame_flags(
        &mut self,
        buf: &[u8],
        buf_size: i32,
        flags: Option<&mut i32>,
    ) -> i32 {
        let mut duration = 0i32;

        if self.valid_extradata != 0 && buf_size > 0 {
            let mut previous_blocksize = self.previous_blocksize;
            let b0 = buf[0];

            if b0 & 1 != 0 {
                // If the user doesn't care about special packets, it's a bad one.
                let flags = match flags {
                    Some(f) => f,
                    None => {
                        av_log(None, AV_LOG_ERROR, "Invalid packet\n");
                        return AVERROR_INVALIDDATA;
                    }
                };

                // Set the flag for which kind of special packet it is.
                if b0 == 1 {
                    *flags |= VORBIS_FLAG_HEADER;
                } else if b0 == 3 {
                    *flags |= VORBIS_FLAG_COMMENT;
                } else if b0 == 5 {
                    *flags |= VORBIS_FLAG_SETUP;
                } else {
                    av_log(
                        None,
                        AV_LOG_VERBOSE,
                        &format!("Ignoring packet with unknown type {b0}\n"),
                    );
                }

                // Special packets have no duration.
                return 0;
            }

            let mode = if self.mode_count == 1 {
                0
            } else {
                (i32::from(b0) & self.mode_mask) >> 1
            };
            if mode >= self.mode_count {
                av_log(None, AV_LOG_ERROR, "Invalid mode in packet\n");
                return AVERROR_INVALIDDATA;
            }
            if self.mode_blocksize[mode as usize] != 0 {
                let flag = i32::from(i32::from(b0) & self.prev_mask != 0);
                previous_blocksize = self.blocksize[flag as usize];
            }
            let current_blocksize = self.blocksize[self.mode_blocksize[mode as usize] as usize];
            duration = (previous_blocksize + current_blocksize) >> 2;
            self.previous_blocksize = current_blocksize;
        }

        duration
    }

    /// `av_vorbis_parse_frame()`.
    pub fn av_vorbis_parse_frame(&mut self, buf: &[u8], buf_size: i32) -> i32 {
        self.av_vorbis_parse_frame_flags(buf, buf_size, None)
    }

    /// `av_vorbis_parse_reset()`.
    pub fn av_vorbis_parse_reset(&mut self) {
        if self.valid_extradata != 0 {
            self.previous_blocksize = self.blocksize[0];
        }
    }

    /// `ff_vorbis_parse_init()`: returns 0 on success, an `AVERROR` code on
    /// failure (the C return value is kept; the caller decides what to do).
    pub fn ff_vorbis_parse_init(&mut self, extradata: &[u8], extradata_size: i32) -> i32 {
        // s->class = &vorbis_parser_class;  (AVClass: not modelled)
        self.extradata_parsed = 1;

        let size = extradata_size.max(0) as usize;
        let data = if extradata.len() >= size {
            &extradata[..size]
        } else {
            extradata
        };
        let headers = match split_xiph_headers(data) {
            Ok(h) => h,
            Err(ret) => {
                av_log(None, AV_LOG_ERROR, "Extradata corrupt.\n");
                return ret;
            }
        };

        let ret = self.parse_id_header(headers[0], headers[0].len() as i32);
        if ret < 0 {
            return ret;
        }

        let ret = self.parse_setup_header(headers[2], headers[2].len() as i32);
        if ret < 0 {
            return ret;
        }

        self.valid_extradata = 1;
        self.previous_blocksize = self.blocksize[self.mode_blocksize[0] as usize];

        0
    }

    /// `av_vorbis_parse_init()`: allocate and initialize the parser from the
    /// extradata (NULL on failure in C, None here).
    #[must_use]
    pub fn av_vorbis_parse_init(extradata: &[u8]) -> Option<VorbisParser> {
        let mut s = VorbisParser::new();
        if s.ff_vorbis_parse_init(extradata, extradata.len() as i32) < 0 {
            return None;
        }
        Some(s)
    }
}

impl ParserImpl for VorbisParser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        // C: if (!s->extradata_parsed && avctx->extradata && avctx->extradata_size)
        if self.extradata_parsed == 0 && avctx.extradata_size != 0 && !avctx.extradata().is_empty() {
            let extra = avctx.extradata();
            let size = avctx.extradata_size;
            // The C return value is ignored (goto end on failure).
            let _ = self.ff_vorbis_parse_init(extra, size);
        }
        if self.valid_extradata == 0 {
            // goto end: always return the full packet.
            let pkt = if buf.is_empty() {
                None
            } else {
                Some(AVPacket::new(buf))
            };
            return Ok((buf.len() as i32, pkt));
        }

        let duration = self.av_vorbis_parse_frame(buf, buf.len() as i32);
        if duration >= 0 {
            s.duration = duration;
        }

        // always return the full packet. this parser isn't doing any splitting
        // or combining, only packet analysis
        let pkt = if buf.is_empty() {
            None
        } else {
            Some(AVPacket::new(buf))
        };
        Ok((buf.len() as i32, pkt))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VORBIS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal valid Vorbis identification header (30 bytes).
    fn id_header(blocksize_byte: u8) -> Vec<u8> {
        let mut h = vec![0u8; 30];
        h[0] = 1;
        h[1..7].copy_from_slice(b"vorbis");
        // vorbis_version = 0 (LE32 at 7..11)
        h[11] = 2; // channels
        h[12..16].copy_from_slice(&44100u32.to_le_bytes());
        // maximum/nominal/minimum bitrate = 0
        h[28] = blocksize_byte;
        h[29] = 1; // framing flag
        h
    }

    #[test]
    fn av_log2_matches_c() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(3), 1);
        assert_eq!(av_log2(62), 5);
        assert_eq!(av_log2(63), 5);
        assert_eq!(av_log2(64), 6);
    }

    #[test]
    fn parse_id_header_rejects_bad_headers() {
        let mut p = VorbisParser::new();
        assert_eq!(p.parse_id_header(&[], 0), AVERROR_INVALIDDATA);
        let mut h = id_header(0xB8);
        h[0] = 2;
        assert_eq!(p.parse_id_header(&h, 30), AVERROR_INVALIDDATA);
        let mut h = id_header(0xB8);
        h[1] = b'X';
        assert_eq!(p.parse_id_header(&h, 30), AVERROR_INVALIDDATA);
        let mut h = id_header(0xB8);
        h[29] = 0;
        assert_eq!(p.parse_id_header(&h, 30), AVERROR_INVALIDDATA);
        assert_eq!(p.parse_id_header(&id_header(0xB8), 30), 0);
        assert_eq!(p.blocksize, [256, 2048]);
    }

    #[test]
    fn frame_flags_special_packets() {
        // Without valid extradata every packet has duration 0 (the C
        // valid_extradata guard skips all packet analysis).
        let mut fresh = VorbisParser::new();
        assert_eq!(fresh.av_vorbis_parse_frame(b"\x01", 1), 0);
        assert_eq!(
            fresh.av_vorbis_parse_frame_flags(b"\x01", 1, None),
            0
        );

        // With valid extradata, special packets need flags; None is the C
        // NULL -> invalid.
        let path = format!(
            "{}/tests/vorbis_parser/vorbis_stereo_44100.extradata.bin",
            env!("CARGO_MANIFEST_DIR")
        );
        let extra = std::fs::read(&path).expect("vorbis extradata fixture");
        let mut p = VorbisParser::new();
        assert_eq!(p.ff_vorbis_parse_init(&extra, extra.len() as i32), 0);
        let mut flags = 0;
        assert_eq!(
            p.av_vorbis_parse_frame_flags(b"\x01", 1, Some(&mut flags)),
            0
        );
        assert_eq!(flags, VORBIS_FLAG_HEADER);
        assert_eq!(
            p.av_vorbis_parse_frame_flags(b"\x01", 1, None),
            AVERROR_INVALIDDATA
        );
        assert_eq!(p.av_vorbis_parse_frame(b"\x01", 1), AVERROR_INVALIDDATA);
    }

    #[test]
    fn init_from_real_extradata() {
        // The committed Ogg/Vorbis fixture extradata (Xiph lacing, as built
        // by the Ogg demuxer's fixup_vorbis_headers).
        let path = format!(
            "{}/tests/vorbis_parser/vorbis_stereo_44100.extradata.bin",
            env!("CARGO_MANIFEST_DIR")
        );
        let extra = std::fs::read(&path).expect("vorbis extradata fixture");
        let mut p = VorbisParser::new();
        assert_eq!(p.ff_vorbis_parse_init(&extra, extra.len() as i32), 0);
        assert_ne!(p.valid_extradata, 0);
        assert!(p.blocksize[0] >= 64);
        assert!(p.blocksize[1] >= p.blocksize[0]);
        assert!((1..=63).contains(&p.mode_count));
        assert!(VorbisParser::av_vorbis_parse_init(&extra).is_some());
        // Garbage extradata fails the Xiph split.
        assert!(VorbisParser::av_vorbis_parse_init(b"garbage").is_none());
        // A truncated setup header fails parse_setup_header.
        let mut p = VorbisParser::new();
        let mut bad = extra.clone();
        bad.truncate(40);
        assert!(p.ff_vorbis_parse_init(&bad, bad.len() as i32) < 0);
    }

    #[test]
    fn descriptor_and_codec_id() {
        let d = VorbisParser::descriptor();
        assert_eq!(d.codec_ids[0], AV_CODEC_ID_VORBIS);
        assert_eq!(VorbisParser::new().codec_id(), AV_CODEC_ID_VORBIS);
    }
}
