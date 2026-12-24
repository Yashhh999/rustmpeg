//! VP9 parser - literal port of `libavcodec/vp9_parser.c` (FFmpeg release/9.1).
//!
//! The parser never splits or buffers: `*out_data = data; *out_size = size;`
//! and it only inspects the uncompressed frame header prefix to fill
//! `AVCodecContext.profile` and `AVCodecParserContext.key_frame` /
//! `pict_type`.
//!
//! Traps:
//! * An empty input returns immediately without touching any field.
//! * `init_get_bits8()` failure (`size > INT_MAX / 8`) returns the input size
//!   without touching any field.
//! * The bit reads use the checked/default reader: past-the-end bits read as
//!   0, so short packets still update `profile` and `pict_type` (e.g. a
//!   one-byte packet `0x00`: profile 0, keyframe = 1).
//! * `profile > 3` returns early after the marker/profile reads, before
//!   updating `profile` (the context field keeps its previous value) or the
//!   key frame fields.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_P: i32 = 2;
/// `AV_PICTURE_TYPE_NONE` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_NONE: i32 = 0;
/// `AV_PROFILE_UNKNOWN` (`libavcodec/avcodec.h`).
pub const AV_PROFILE_UNKNOWN: i32 = -99;

/// VP9 parser (`ff_vp9_parser`).
#[derive(Debug, Clone)]
pub struct Vp9Parser {
    /// `AVCodecParserContext.key_frame` (initialized to -1 by `av_parser_init`).
    pub key_frame: i32,
    /// `AVCodecParserContext.pict_type` (initialized to I by `av_parser_init`).
    pub pict_type: i32,
    /// `AVCodecContext.profile`.
    pub profile: i32,
}

impl Default for Vp9Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9Parser {
    #[must_use]
    pub fn new() -> Self {
        // av_parser_init(): pict_type = AV_PICTURE_TYPE_I, key_frame = -1;
        // AVCodecContext defaults: profile = AV_PROFILE_UNKNOWN (-99).
        Self {
            key_frame: -1,
            pict_type: AV_PICTURE_TYPE_I,
            profile: AV_PROFILE_UNKNOWN,
        }
    }

    /// Apply the C `parse()` field updates for one packet and return the
    /// value C returns (`size` in every path).
    pub fn parse_fields(&mut self, data: &[u8]) -> i32 {
        let size = data.len() as i32;

        // if (!size || (res = init_get_bits8(&gb, data, size)) < 0)
        //     return size; // parsers can't return errors
        if data.is_empty() || data.len() > (i32::MAX as usize) / 8 {
            return size;
        }

        let mut gb = GetBitContext::init_get_bits(data);
        gb.skip_bits(2); // frame marker
        let mut profile = gb.get_bits1();
        profile |= gb.get_bits1() << 1;
        if profile == 3 {
            profile += gb.get_bits1();
        }
        if profile > 3 {
            return size;
        }

        self.profile = profile as i32;

        let keyframe = if gb.get_bits1() != 0 {
            false
        } else {
            gb.get_bits1() == 0
        };

        if !keyframe {
            self.pict_type = AV_PICTURE_TYPE_P;
            self.key_frame = 0;
        } else {
            self.pict_type = AV_PICTURE_TYPE_I;
            self.key_frame = 1;
        }

        size
    }
}

impl Parser for Vp9Parser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let ret = self.parse_fields(data);
        let consumed = ret.max(0) as usize;
        if data.is_empty() {
            return Ok((consumed, None));
        }
        Ok((consumed, Some(AVPacket::new(data))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VP9
    }
}
