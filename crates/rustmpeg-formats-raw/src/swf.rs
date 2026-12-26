//! Flash Compatible Streaming Format — shared constants and codec tags.
//!
//! Port of `libavformat/swf.c` (`ff_swf_codec_tags`) and the `libavformat/swf.h`
//! tag/flag enum (FFmpeg release/9.1). The demuxer lives in [`crate::swfdec`]
//! (`swfdec.c`) and the muxer in [`crate::swfenc`] (`swfenc.c`); both include
//! `swf.h` and link `swf.c`, so the shared surface is factored out here.
//!
//! ```text
//! file: "FWS" (uncompressed) or "CWS" (zlib-compressed body)
//!       u8  version
//!       u32le file length (dummy while writing)
//!       RECT (5-bit nbits, then 4 * nbits bits: xmin/xmax/ymin/ymax)
//!       u16le frame rate (8.8 fixed point)
//!       u16le frame count (dummy while writing)
//!       tags: u16le (code << 6) | len, len == 0x3f -> u32le len follows
//! ```
//!
//! The demuxer emits packets for `DefineBitmapLossless` (zlib-inflated raw
//! bitmaps), `VideoFrame`, `DefineSound`, `StreamBlock` and `JPEG2` tags and
//! creates streams on demand (`AVFMTCTX_NOHEADER`). The muxer only accepts
//! MP3 audio and FLV1/FlashSV/VP6/PNG/MJPEG video and back-patches the file
//! size and frame count in the trailer.

use rustmpeg_codec_core::codec_id::*;

/// `DUMMY_FILE_SIZE` (swf.h): placeholder file length, patched in the trailer.
pub const DUMMY_FILE_SIZE: u32 = 100 * 1024 * 1024;
/// `DUMMY_DURATION` (swf.h): placeholder frame count base, in seconds.
pub const DUMMY_DURATION: i64 = 600;

/// `TAG_END` (swf.h).
pub const TAG_END: i32 = 0;
/// `TAG_SHOWFRAME` (swf.h).
pub const TAG_SHOWFRAME: i32 = 1;
/// `TAG_DEFINESHAPE` (swf.h).
pub const TAG_DEFINESHAPE: i32 = 2;
/// `TAG_FREECHARACTER` (swf.h).
pub const TAG_FREECHARACTER: i32 = 3;
/// `TAG_PLACEOBJECT` (swf.h).
pub const TAG_PLACEOBJECT: i32 = 4;
/// `TAG_REMOVEOBJECT` (swf.h).
pub const TAG_REMOVEOBJECT: i32 = 5;
/// `TAG_DEFINEBITS` (swf.h).
pub const TAG_DEFINEBITS: i32 = 6;
/// `TAG_DEFINEBUTTON` (swf.h).
pub const TAG_DEFINEBUTTON: i32 = 7;
/// `TAG_JPEGTABLES` (swf.h).
pub const TAG_JPEGTABLES: i32 = 8;
/// `TAG_SETBACKGROUNDCOLOR` (swf.h).
pub const TAG_SETBACKGROUNDCOLOR: i32 = 9;
/// `TAG_DEFINEFONT` (swf.h).
pub const TAG_DEFINEFONT: i32 = 10;
/// `TAG_DEFINETEXT` (swf.h).
pub const TAG_DEFINETEXT: i32 = 11;
/// `TAG_DOACTION` (swf.h).
pub const TAG_DOACTION: i32 = 12;
/// `TAG_DEFINEFONTINFO` (swf.h).
pub const TAG_DEFINEFONTINFO: i32 = 13;
/// `TAG_DEFINESOUND` (swf.h).
pub const TAG_DEFINESOUND: i32 = 14;
/// `TAG_STARTSOUND` (swf.h).
pub const TAG_STARTSOUND: i32 = 15;
/// `TAG_DEFINEBUTTONSOUND` (swf.h).
pub const TAG_DEFINEBUTTONSOUND: i32 = 17;
/// `TAG_STREAMHEAD` (swf.h).
pub const TAG_STREAMHEAD: i32 = 18;
/// `TAG_STREAMBLOCK` (swf.h).
pub const TAG_STREAMBLOCK: i32 = 19;
/// `TAG_DEFINEBITSLOSSLESS` (swf.h).
pub const TAG_DEFINEBITSLOSSLESS: i32 = 20;
/// `TAG_JPEG2` (swf.h).
pub const TAG_JPEG2: i32 = 21;
/// `TAG_DEFINESHAPE2` (swf.h).
pub const TAG_DEFINESHAPE2: i32 = 22;
/// `TAG_DEFINEBUTTONCXFORM` (swf.h).
pub const TAG_DEFINEBUTTONCXFORM: i32 = 23;
/// `TAG_PROTECT` (swf.h).
pub const TAG_PROTECT: i32 = 24;
/// `TAG_PLACEOBJECT2` (swf.h).
pub const TAG_PLACEOBJECT2: i32 = 26;
/// `TAG_REMOVEOBJECT2` (swf.h).
pub const TAG_REMOVEOBJECT2: i32 = 28;
/// `TAG_DEFINESHAPE3` (swf.h).
pub const TAG_DEFINESHAPE3: i32 = 32;
/// `TAG_DEFINETEXT2` (swf.h).
pub const TAG_DEFINETEXT2: i32 = 33;
/// `TAG_DEFINEBUTTON2` (swf.h).
pub const TAG_DEFINEBUTTON2: i32 = 34;
/// `TAG_DEFINEBITSJPEG3` (swf.h).
pub const TAG_DEFINEBITSJPEG3: i32 = 35;
/// `TAG_DEFINEBITSLOSSLESS2` (swf.h).
pub const TAG_DEFINEBITSLOSSLESS2: i32 = 36;
/// `TAG_DEFINEEDITTEXT` (swf.h).
pub const TAG_DEFINEEDITTEXT: i32 = 37;
/// `TAG_DEFINESPRITE` (swf.h).
pub const TAG_DEFINESPRITE: i32 = 39;
/// `TAG_FRAMELABEL` (swf.h).
pub const TAG_FRAMELABEL: i32 = 43;
/// `TAG_STREAMHEAD2` (swf.h).
pub const TAG_STREAMHEAD2: i32 = 45;
/// `TAG_DEFINEMORPHSHAPE` (swf.h).
pub const TAG_DEFINEMORPHSHAPE: i32 = 46;
/// `TAG_DEFINEFONT2` (swf.h).
pub const TAG_DEFINEFONT2: i32 = 48;
/// `TAG_EXPORTASSETS` (swf.h).
pub const TAG_EXPORTASSETS: i32 = 56;
/// `TAG_IMPORTASSETS` (swf.h).
pub const TAG_IMPORTASSETS: i32 = 57;
/// `TAG_ENABLEDEBUGGER` (swf.h).
pub const TAG_ENABLEDEBUGGER: i32 = 58;
/// `TAG_DOINITACTION` (swf.h).
pub const TAG_DOINITACTION: i32 = 59;
/// `TAG_VIDEOSTREAM` (swf.h).
pub const TAG_VIDEOSTREAM: i32 = 60;
/// `TAG_VIDEOFRAME` (swf.h).
pub const TAG_VIDEOFRAME: i32 = 61;
/// `TAG_DEFINEFONTINFO2` (swf.h).
pub const TAG_DEFINEFONTINFO2: i32 = 62;
/// `TAG_ENABLEDEBUGGER2` (swf.h).
pub const TAG_ENABLEDEBUGGER2: i32 = 64;
/// `TAG_SCRIPTLIMITS` (swf.h).
pub const TAG_SCRIPTLIMITS: i32 = 65;
/// `TAG_SETTABINDEX` (swf.h).
pub const TAG_SETTABINDEX: i32 = 66;
/// `TAG_FILEATTRIBUTES` (swf.h).
pub const TAG_FILEATTRIBUTES: i32 = 69;
/// `TAG_PLACEOBJECT3` (swf.h).
pub const TAG_PLACEOBJECT3: i32 = 70;
/// `TAG_IMPORTASSETS2` (swf.h).
pub const TAG_IMPORTASSETS2: i32 = 71;
/// `TAG_DEFINEFONTALIGNZONES` (swf.h).
pub const TAG_DEFINEFONTALIGNZONES: i32 = 73;
/// `TAG_CSMTEXTSETTINGS` (swf.h).
pub const TAG_CSMTEXTSETTINGS: i32 = 74;
/// `TAG_DEFINEFONT3` (swf.h).
pub const TAG_DEFINEFONT3: i32 = 75;
/// `TAG_SYMBOLCLASS` (swf.h).
pub const TAG_SYMBOLCLASS: i32 = 76;
/// `TAG_METADATA` (swf.h).
pub const TAG_METADATA: i32 = 77;
/// `TAG_DEFINESCALINGGRID` (swf.h).
pub const TAG_DEFINESCALINGGRID: i32 = 78;
/// `TAG_DOABC` (swf.h).
pub const TAG_DOABC: i32 = 82;
/// `TAG_DEFINESHAPE4` (swf.h).
pub const TAG_DEFINESHAPE4: i32 = 83;
/// `TAG_DEFINEMORPHSHAPE2` (swf.h).
pub const TAG_DEFINEMORPHSHAPE2: i32 = 84;
/// `TAG_DEFINESCENEANDFRAMELABELDATA` (swf.h).
pub const TAG_DEFINESCENEANDFRAMELABELDATA: i32 = 86;
/// `TAG_DEFINEBINARYDATA` (swf.h).
pub const TAG_DEFINEBINARYDATA: i32 = 87;
/// `TAG_DEFINEFONTNAME` (swf.h).
pub const TAG_DEFINEFONTNAME: i32 = 88;
/// `TAG_STARTSOUND2` (swf.h).
pub const TAG_STARTSOUND2: i32 = 89;
/// `TAG_DEFINEBITSJPEG4` (swf.h).
pub const TAG_DEFINEBITSJPEG4: i32 = 90;
/// `TAG_DEFINEFONT4` (swf.h).
pub const TAG_DEFINEFONT4: i32 = 91;

/// `TAG_LONG` (swf.h): tag code bit ORed in when the 6-bit length overflows.
pub const TAG_LONG: i32 = 0x100;

/// `FLAG_MOVETO` (swf.h): shape flag.
pub const FLAG_MOVETO: i32 = 0x01;
/// `FLAG_SETFILL0` (swf.h): shape flag.
pub const FLAG_SETFILL0: i32 = 0x02;
/// `FLAG_SETFILL1` (swf.h): shape flag.
pub const FLAG_SETFILL1: i32 = 0x04;

/// `BITMAP_ID` (swf.h): character id used by the muxer.
pub const BITMAP_ID: i32 = 0;
/// `VIDEO_ID` (swf.h): character id used by the muxer.
pub const VIDEO_ID: i32 = 0;
/// `SHAPE_ID` (swf.h): character id used by the muxer.
pub const SHAPE_ID: i32 = 1;

/// `FRAC_BITS` (swfenc.c): fixed-point fraction bits for matrices.
pub const FRAC_BITS: i32 = 16;

/// `AUDIO_FIFO_SIZE` (swfenc.c): MP3 audio FIFO capacity in bytes.
pub const AUDIO_FIFO_SIZE: usize = 65536;

/// `ff_swf_codec_tags` (swf.c): video codec id -> SWF codec tag.
const SWF_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_FLV1, 0x02),
    (AV_CODEC_ID_FLASHSV, 0x03),
    (AV_CODEC_ID_VP6F, 0x04),
    (AV_CODEC_ID_VP6A, 0x05),
];

/// `ff_codec_get_id(ff_swf_codec_tags, tag)`: first matching tag, else
/// `AV_CODEC_ID_NONE`.
#[must_use]
pub fn swf_codec_get_id(tag: u32) -> i32 {
    for &(id, t) in SWF_CODEC_TAGS {
        if t == tag {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(ff_swf_codec_tags, codec_id)`: first matching id, else 0.
#[must_use]
pub fn swf_codec_get_tag(codec_id: i32) -> u32 {
    for &(id, t) in SWF_CODEC_TAGS {
        if id == codec_id {
            return t;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_tags_roundtrip() {
        assert_eq!(swf_codec_get_id(0x02), AV_CODEC_ID_FLV1);
        assert_eq!(swf_codec_get_id(0x03), AV_CODEC_ID_FLASHSV);
        assert_eq!(swf_codec_get_id(0x04), AV_CODEC_ID_VP6F);
        assert_eq!(swf_codec_get_id(0x05), AV_CODEC_ID_VP6A);
        assert_eq!(swf_codec_get_id(0x06), AV_CODEC_ID_NONE);
        assert_eq!(swf_codec_get_id(0), AV_CODEC_ID_NONE);
        assert_eq!(swf_codec_get_tag(AV_CODEC_ID_FLV1), 0x02);
        assert_eq!(swf_codec_get_tag(AV_CODEC_ID_FLASHSV), 0x03);
        assert_eq!(swf_codec_get_tag(AV_CODEC_ID_VP6F), 0x04);
        assert_eq!(swf_codec_get_tag(AV_CODEC_ID_VP6A), 0x05);
        assert_eq!(swf_codec_get_tag(AV_CODEC_ID_PNG), 0);
    }

    #[test]
    fn tag_constants_match_swf_h() {
        assert_eq!(TAG_END, 0);
        assert_eq!(TAG_SHOWFRAME, 1);
        assert_eq!(TAG_DEFINESOUND, 14);
        assert_eq!(TAG_STREAMHEAD, 18);
        assert_eq!(TAG_STREAMBLOCK, 19);
        assert_eq!(TAG_DEFINEBITSLOSSLESS, 20);
        assert_eq!(TAG_JPEG2, 21);
        assert_eq!(TAG_PLACEOBJECT2, 26);
        assert_eq!(TAG_STREAMHEAD2, 45);
        assert_eq!(TAG_VIDEOSTREAM, 60);
        assert_eq!(TAG_VIDEOFRAME, 61);
        assert_eq!(TAG_FILEATTRIBUTES, 69);
        assert_eq!(TAG_DEFINEBITSLOSSLESS2, 36);
        assert_eq!(TAG_LONG, 0x100);
        assert_eq!(SHAPE_ID, 1);
        assert_eq!(BITMAP_ID, 0);
        assert_eq!(VIDEO_ID, 0);
    }
}
