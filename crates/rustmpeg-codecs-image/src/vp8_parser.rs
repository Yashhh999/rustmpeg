//! VP8 parser - literal port of `libavcodec/vp8_parser.c` (FFmpeg release/9.1).
//!
//! The parser never splits or buffers: it passes every input buffer through
//! as one packet and fills the `AVCodecParserContext` / `AVCodecContext`
//! fields the C parser writes (profile, key_frame, pict_type, format,
//! field_order, picture_structure and, for key frames, width/height plus the
//! 16-aligned coded dimensions).
//!
//! Trap: the C parser logs an error and returns early on an invalid profile
//! (`profile > 3`) or an invalid key-frame sync code, leaving every field
//! untouched - it does NOT reset the fields set by a previous valid packet.
//! `width`/`height` also stay untouched for a key frame shorter than 10 bytes.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP8;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_P: i32 = 2;
/// `AV_PICTURE_TYPE_NONE` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_NONE: i32 = 0;
/// `AV_FIELD_PROGRESSIVE` (`libavutil/pixfmt.h`).
pub const AV_FIELD_PROGRESSIVE: i32 = 1;
/// `AV_PICTURE_STRUCTURE_FRAME` (`libavutil/avutil.h`).
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;
/// `AV_PIX_FMT_NONE` (`libavutil/pixfmt.h`).
pub const AV_PIX_FMT_NONE: i32 = -1;
/// `AV_PROFILE_UNKNOWN` (`libavcodec/avcodec.h`), the default of a fresh
/// `AVCodecContext` (`avcodec_get_context_defaults3`).
pub const AV_PROFILE_UNKNOWN: i32 = -99;

/// VP8 parser (`ff_vp8_parser`).
#[derive(Debug, Clone)]
pub struct Vp8Parser {
    /// `AVCodecParserContext.key_frame` (initialized to -1 by `av_parser_init`).
    pub key_frame: i32,
    /// `AVCodecParserContext.pict_type` (initialized to I by `av_parser_init`).
    pub pict_type: i32,
    /// `AVCodecContext.profile`.
    pub profile: i32,
    /// `AVCodecParserContext.format` (initialized to -1 by `av_parser_init`).
    pub format: i32,
    /// `AVCodecParserContext.field_order`.
    pub field_order: i32,
    /// `AVCodecParserContext.picture_structure`.
    pub picture_structure: i32,
    /// `AVCodecParserContext.width`.
    pub width: i32,
    /// `AVCodecParserContext.height`.
    pub height: i32,
    /// `AVCodecParserContext.coded_width`.
    pub coded_width: i32,
    /// `AVCodecParserContext.coded_height`.
    pub coded_height: i32,
}

impl Default for Vp8Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8Parser {
    #[must_use]
    pub fn new() -> Self {
        // av_parser_init() zeroes the context then sets:
        //   s->pict_type = AV_PICTURE_TYPE_I;
        //   s->key_frame = -1;
        //   s->format    = -1;
        // AVCodecContext defaults (avcodec_get_context_defaults3) set
        // profile = AV_PROFILE_UNKNOWN (-99).
        Self {
            key_frame: -1,
            pict_type: AV_PICTURE_TYPE_I,
            profile: AV_PROFILE_UNKNOWN,
            format: AV_PIX_FMT_NONE,
            field_order: 0,
            picture_structure: 0,
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
        }
    }

    /// Apply the C `parse()` field updates for one packet and return the
    /// value C returns (`buf_size` in every path).
    ///
    /// The output buffer/pointer are always the input unchanged
    /// (`*poutbuf = buf; *poutbuf_size = buf_size;`).
    pub fn parse_fields(&mut self, data: &[u8]) -> i32 {
        let buf_size = data.len() as i32;

        // int buf_size is the C parameter type; a slice longer than
        // INT_MAX is impossible to allocate here, but keep the C truncation.
        if buf_size < 3 {
            return buf_size;
        }

        let frame_type = u32::from(data[0] & 1);
        let profile = u32::from((data[0] >> 1) & 7);
        if profile > 3 {
            // av_log(avctx, AV_LOG_ERROR, "Invalid profile %u.\n", profile);
            return buf_size;
        }

        self.profile = profile as i32;
        self.key_frame = i32::from(frame_type == 0);
        self.pict_type = if frame_type != 0 {
            AV_PICTURE_TYPE_P
        } else {
            AV_PICTURE_TYPE_I
        };
        self.format = AV_PIX_FMT_YUV420P;
        self.field_order = AV_FIELD_PROGRESSIVE;
        self.picture_structure = AV_PICTURE_STRUCTURE_FRAME;

        if frame_type == 0 {
            if buf_size < 10 {
                return buf_size;
            }
            // AV_RL24(buf + 3)
            let sync_code =
                u32::from(data[3]) | (u32::from(data[4]) << 8) | (u32::from(data[5]) << 16);
            if sync_code != 0x2a019d {
                // av_log(avctx, AV_LOG_ERROR, "Invalid sync code %06x.\n", sync_code);
                return buf_size;
            }
            // AV_RL16(buf + 6) & 0x3fff / AV_RL16(buf + 8) & 0x3fff
            let width = (u32::from(data[6]) | (u32::from(data[7]) << 8)) & 0x3fff;
            let height = (u32::from(data[8]) | (u32::from(data[9]) << 8)) & 0x3fff;

            self.width = width as i32;
            self.height = height as i32;
            // FFALIGN(x, 16) on unsigned int then assigned to int.
            self.coded_width = ((width + 15) & !15) as i32;
            self.coded_height = ((height + 15) & !15) as i32;
        }

        buf_size
    }
}

impl Parser for Vp8Parser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let ret = self.parse_fields(data);
        let consumed = ret.max(0) as usize;
        if data.is_empty() {
            return Ok((consumed, None));
        }
        Ok((consumed, Some(AVPacket::new(data))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VP8
    }
}
