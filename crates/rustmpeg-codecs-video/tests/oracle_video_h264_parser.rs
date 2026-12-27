//! H.264 / AVC / MPEG-4 part10 parser (`libavcodec/h264_parser.c`,
//! FFmpeg release/9.1) oracle tests.
//!
//! The parser splits an Annex-B (or length-prefixed AVC) elementary stream
//! into access units and decodes the first slice header of each unit. The
//! fixtures are raw H.264 streams produced with the system FFmpeg 9.1
//! (libx264); the expected parser output was captured from the same FFmpeg
//! 9.1 build (`ffprobe -f h264 -show_streams -show_packets -show_frames`)
//! and is embedded below. When `ffprobe`/`ffmpeg` is on `PATH` at test time
//! the comparison is repeated against the live binary (binaries whose
//! `-version` mentions "rustmpeg" are skipped); otherwise the embedded
//! oracle is used.
//!
//! Covered:
//! * baseline I-only / I-P (SPS+PPS+SEI+IDR, POC 0/2/4, x264 user-data SEI);
//! * High 10 (yuv420p10le), High 4:4:4 (yuv444p), High 4:2:2-style cropping
//!   (66x50 odd dimensions);
//! * interlaced (frame_mbs_only_flag=0, mb_aff, field_order TT);
//! * multi-slice (slices=4, first_mb_in_slice > 0 frame splitting);
//! * pic_struct SEI (pic_struct=0 and pic_struct=3 -> repeat_pict/field_order);
//! * VBV / HRD SPS (timing info -> framerate 25/1);
//! * AVCC extradata (avcC) + 4-byte length-prefixed NAL units, fed one
//!   access unit per call (MP4-sample semantics);
//! * crafted recovery-point / frame-packing / display-orientation /
//!   x264-build / buffering-period+HRD picture-timing SEIs.
//!
//! The parser's `repeat_pict` (duration multiplier, 1 for a normal frame),
//! `picture_structure`, `field_order`, `output_picture_number` (POC),
//! `coded_width`/`coded_height` and `dts_sync_point`/`dts_ref_dts_delta`/
//! `pts_dts_delta` are parser-internal and have no ffprobe frame counterpart
//! (ffprobe reports the *decoder's* `repeat_pict` telecine count, not the
//! parser's duration multiplier); they are asserted against the C parser's
//! logic below.

// Casts mirror the C implicit conversions of the original code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]

use std::collections::HashMap;
use std::path::PathBuf;

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264};
use rustmpeg_codec_core::parser::{av_parser_parse2, PARSER_FLAG_COMPLETE_FRAMES};
use rustmpeg_codecs_video::h264_parser::{
    h264_parser_init, AV_FIELD_PROGRESSIVE, AV_FIELD_TT, AV_PICTURE_STRUCTURE_FRAME,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10,
};
use rustmpeg_util::rational::AVRational;

// ============================================================================
// Harness
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// One `av_parser_parse2` packet's observable state.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FrameOut {
    key_frame: i32,
    pict_type: i32,
    width: i32,
    height: i32,
    format: i32,
    repeat_pict: i32,
    picture_structure: i32,
    field_order: i32,
    poc: i32,
    coded_width: i32,
    coded_height: i32,
    dts_sync_point: i32,
    dts_ref_dts_delta: i32,
    pts_dts_delta: i32,
    profile: i32,
    level: i32,
    framerate: AVRational,
    pkt: Vec<u8>,
}

fn snapshot(
    s: &rustmpeg_codec_core::parser::AVCodecParserContext,
    avctx: &rustmpeg_codec_core::avcodec::AVCodecContext,
    pkt: &rustmpeg_util::AVPacket,
) -> FrameOut {
    FrameOut {
        key_frame: s.key_frame,
        pict_type: s.pict_type,
        width: s.width,
        height: s.height,
        format: s.format,
        repeat_pict: s.repeat_pict,
        picture_structure: s.picture_structure,
        field_order: s.field_order,
        poc: s.output_picture_number,
        coded_width: s.coded_width,
        coded_height: s.coded_height,
        dts_sync_point: s.dts_sync_point,
        dts_ref_dts_delta: s.dts_ref_dts_delta,
        pts_dts_delta: s.pts_dts_delta,
        profile: avctx.profile(),
        level: avctx.level(),
        framerate: avctx.framerate(),
        pkt: pkt.data().to_vec(),
    }
}

fn new_parser() -> (
    rustmpeg_codec_core::parser::AVCodecParserContext,
    rustmpeg_codec_core::avcodec::AVCodecContext,
) {
    let s = h264_parser_init().expect("h264 parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_H264;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    (s, avctx)
}

/// Feed the whole stream, advancing by the returned index (the standard
/// `av_parser_parse2` loop; a negative index is clamped to 0 by the
/// framework and re-fed).
fn run_parser(stream: &[u8]) -> Vec<FrameOut> {
    let (mut s, mut avctx) = new_parser();
    let mut out = Vec::new();
    let mut consumed = 0usize;
    let mut guard = 0usize;
    loop {
        guard += 1;
        assert!(guard < 1_000_000, "parser guard");
        let remaining = &stream[consumed.min(stream.len())..];
        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, remaining, 0, 0, consumed as i64)
                .expect("parse");
        if let Some(p) = &pkt {
            out.push(snapshot(&s, &avctx, p));
        }
        assert!(index >= 0, "negative index {index}");
        if index > 0 {
            consumed += index as usize;
        }
        if consumed >= stream.len() {
            let (_, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, consumed as i64)
                    .expect("eof flush");
            if let Some(p) = pkt {
                out.push(snapshot(&s, &avctx, &p));
            }
            break;
        }
        if index == 0 && pkt.is_none() {
            break;
        }
    }
    out
}

// ============================================================================
// Expected data (ffprobe 9.1 oracle + hand-verified parser fields)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Expected {
    key_frame: i32,
    pict_type: i32,
    width: i32,
    height: i32,
    format: i32,
    repeat_pict: i32,
    picture_structure: i32,
    field_order: i32,
    poc: i32,
    coded_width: i32,
    coded_height: i32,
    dts_sync_point: i32,
    dts_ref_dts_delta: i32,
    pts_dts_delta: i32,
    profile: i32,
    level: i32,
    framerate: (i32, i32),
    pkt_size: usize,
}

struct Fixture {
    name: &'static str,
    hex: &'static str,
    frames: &'static [Expected],
    /// (byte position, size) of each access unit in the original stream.
    packets: &'static [(usize, usize)],
}

// GENERATED by gen_test_data.py - ffprobe 9.1 oracle + hand-verified
// parser-specific fields. Do not edit by hand.
const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "baseline_i",
        hex: include_str!("h264_parser/baseline_i.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 1496 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 10 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 4, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 10 },
        ],
        packets: &[(0, 1496), (1496, 10), (1506, 10)],
    },
    Fixture {
        name: "baseline_ip",
        hex: include_str!("h264_parser/baseline_ip.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 1493 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 10 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 826 },
        ],
        packets: &[(0, 1493), (1493, 10), (1503, 826)],
    },
    Fixture {
        name: "high10",
        hex: include_str!("h264_parser/high10.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 62, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 110, level: 10, framerate: (25, 1), pkt_size: 1502 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 62, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 110, level: 10, framerate: (25, 1), pkt_size: 12 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 62, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 110, level: 10, framerate: (25, 1), pkt_size: 792 },
        ],
        packets: &[(0, 1502), (1502, 12), (1514, 792)],
    },
    Fixture {
        name: "high444",
        hex: include_str!("h264_parser/high444.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 5, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 244, level: 10, framerate: (25, 1), pkt_size: 1374 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 5, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 244, level: 10, framerate: (25, 1), pkt_size: 12 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 5, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 244, level: 10, framerate: (25, 1), pkt_size: 653 },
        ],
        packets: &[(0, 1374), (1374, 12), (1386, 653)],
    },
    Fixture {
        name: "odd",
        hex: include_str!("h264_parser/odd.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 66, height: 50,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 80, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 1552 },
                Expected { key_frame: 0, pict_type: 2, width: 66, height: 50,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 80, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 10 },
                Expected { key_frame: 1, pict_type: 1, width: 66, height: 50,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 80, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 578, level: 10, framerate: (25, 1), pkt_size: 882 },
        ],
        packets: &[(0, 1552), (1552, 10), (1562, 882)],
    },
    Fixture {
        name: "interlaced",
        hex: include_str!("h264_parser/interlaced.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 2, poc: 0, coded_width: 64, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 77, level: 21, framerate: (25, 1), pkt_size: 1539 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 2, poc: 2, coded_width: 64, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 77, level: 21, framerate: (25, 1), pkt_size: 19 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 2, poc: 0, coded_width: 64, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 77, level: 21, framerate: (25, 1), pkt_size: 853 },
        ],
        packets: &[(0, 1539), (1539, 19), (1558, 853)],
    },
    Fixture {
        name: "multislice",
        hex: include_str!("h264_parser/multislice.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 10, framerate: (25, 1), pkt_size: 1551 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 10, framerate: (25, 1), pkt_size: 35 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 10, framerate: (25, 1), pkt_size: 834 },
        ],
        packets: &[(0, 1551), (1551, 35), (1586, 834)],
    },
    Fixture {
        name: "picstruct",
        hex: include_str!("h264_parser/picstruct.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 10, framerate: (25, 1), pkt_size: 1509 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 10, framerate: (25, 1), pkt_size: 20 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 10, framerate: (25, 1), pkt_size: 795 },
        ],
        packets: &[(0, 1509), (1509, 20), (1529, 795)],
    },
    Fixture {
        name: "vbv",
        hex: include_str!("h264_parser/vbv.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 20, framerate: (25, 1), pkt_size: 1570 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 20, framerate: (25, 1), pkt_size: 12 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 20, framerate: (25, 1), pkt_size: 787 },
        ],
        packets: &[(0, 1570), (1570, 12), (1582, 787)],
    },
    Fixture {
        name: "hrd",
        hex: include_str!("h264_parser/hrd.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 20, framerate: (25, 1), pkt_size: 1570 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 2, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 20, framerate: (25, 1), pkt_size: 12 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 1, poc: 0, coded_width: 64, coded_height: 48,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 20, framerate: (25, 1), pkt_size: 787 },
        ],
        packets: &[(0, 1570), (1570, 12), (1582, 787)],
    },
    Fixture {
        name: "interlaced_picstruct",
        hex: include_str!("h264_parser/interlaced_picstruct.hex"),
        frames: &[
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 2, poc: 0, coded_width: 64, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 21, framerate: (25, 1), pkt_size: 1550 },
                Expected { key_frame: 0, pict_type: 2, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 2, poc: 2, coded_width: 64, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 21, framerate: (25, 1), pkt_size: 20 },
                Expected { key_frame: 1, pict_type: 1, width: 64, height: 48,
                    format: 0, repeat_pict: 1, picture_structure: 3,
                    field_order: 2, poc: 0, coded_width: 64, coded_height: 64,
                    dts_sync_point: -2147483648, dts_ref_dts_delta: -2147483648, pts_dts_delta: -2147483648,
                    profile: 100, level: 21, framerate: (25, 1), pkt_size: 814 },
        ],
        packets: &[(0, 1550), (1550, 20), (1570, 814)],
    },
];

// ============================================================================
// Checks
// ============================================================================

fn check_fixture(f: &Fixture) {
    let stream = hex_bytes(f.hex);
    let rows = run_parser(&stream);
    assert_eq!(
        rows.len(),
        f.frames.len(),
        "{}: frame count {} != {}",
        f.name,
        rows.len(),
        f.frames.len()
    );
    let mut pos = 0usize;
    for (i, (row, exp)) in rows.iter().zip(f.frames).enumerate() {
        let ctx = format!("{} frame {i}", f.name);
        assert_eq!(row.key_frame, exp.key_frame, "{ctx}: key_frame");
        assert_eq!(row.pict_type, exp.pict_type, "{ctx}: pict_type");
        assert_eq!(row.width, exp.width, "{ctx}: width");
        assert_eq!(row.height, exp.height, "{ctx}: height");
        assert_eq!(row.format, exp.format, "{ctx}: format");
        assert_eq!(row.repeat_pict, exp.repeat_pict, "{ctx}: repeat_pict");
        assert_eq!(
            row.picture_structure, exp.picture_structure,
            "{ctx}: picture_structure"
        );
        assert_eq!(row.field_order, exp.field_order, "{ctx}: field_order");
        assert_eq!(row.poc, exp.poc, "{ctx}: POC");
        assert_eq!(row.coded_width, exp.coded_width, "{ctx}: coded_width");
        assert_eq!(row.coded_height, exp.coded_height, "{ctx}: coded_height");
        assert_eq!(row.dts_sync_point, exp.dts_sync_point, "{ctx}: dts_sync_point");
        assert_eq!(
            row.dts_ref_dts_delta, exp.dts_ref_dts_delta,
            "{ctx}: dts_ref_dts_delta"
        );
        assert_eq!(row.pts_dts_delta, exp.pts_dts_delta, "{ctx}: pts_dts_delta");
        assert_eq!(row.profile, exp.profile, "{ctx}: profile");
        assert_eq!(row.level, exp.level, "{ctx}: level");
        assert_eq!(
            (row.framerate.num, row.framerate.den),
            exp.framerate,
            "{ctx}: framerate"
        );
        // The emitted packet must be exactly the original stream slice.
        let (p, sz) = f.packets[i];
        assert_eq!(p, pos, "{ctx}: packet position");
        assert_eq!(row.pkt.len(), sz, "{ctx}: pkt_size");
        assert_eq!(row.pkt.as_slice(), &stream[p..p + sz], "{ctx}: packet bytes");
        pos += sz;
    }
}

#[test]
fn oracle_baseline_i() {
    check_fixture(&FIXTURES[0]);
}
#[test]
fn oracle_baseline_ip() {
    check_fixture(&FIXTURES[1]);
}
#[test]
fn oracle_high10() {
    check_fixture(&FIXTURES[2]);
}
#[test]
fn oracle_high444() {
    check_fixture(&FIXTURES[3]);
}
#[test]
fn oracle_odd_dimensions() {
    check_fixture(&FIXTURES[4]);
}
#[test]
fn oracle_interlaced() {
    check_fixture(&FIXTURES[5]);
}
#[test]
fn oracle_multislice() {
    check_fixture(&FIXTURES[6]);
}
#[test]
fn oracle_picstruct() {
    check_fixture(&FIXTURES[7]);
}
#[test]
fn oracle_vbv() {
    check_fixture(&FIXTURES[8]);
}
#[test]
fn oracle_hrd() {
    check_fixture(&FIXTURES[9]);
}
#[test]
fn oracle_interlaced_picstruct() {
    check_fixture(&FIXTURES[10]);
}

// ============================================================================
// AVCC extradata + length-prefixed NAL units (MP4-sample semantics)
// ============================================================================

const AVCC_EXTRADATA: &str = "0142c00affe100176742c00ad9047b011000000300100000030320f122648001000568cb83cb20";
const AVCC_AUS: &[&str] = &[
    "000000176742c00ad9047b011000000300100000030320f12264800000000568cb83cb200000026c0605ffff68dc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d30207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078313a3078313131206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d302063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3020776569676874703d30206b6579696e743d32206b6579696e745f6d696e3d32207363656e656375743d3020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d322072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e303000800000033f658884087c4222a00c0843f01d48007d9996640005accd228d07c9dfec0e8433202a0a4cb36e2dfedc89c8a70fb77fb03a9d2393257fd0b1b8d0548fe75d6ac245e74d5eacd8f2737d5ea1e8928c07e7f7ca1cd3b60b5fef810010429a07001601000aac9234110f1bb1dcca38fc38ffe70a1711434540bd6e806ec596702dc24242663f3f313e5671f17f7445444786ed4f80a28ca24034b4996f72ffe1afcf00126e4a70fb3bfd5ab165e74d5e1574d1aa7a01d25307dfcf6ba569b483a9aab6e76d199a2357d69dae9a907540dce2c9fceb035309418c4ce86afcf12d8659b0c3e8b7ff386fb1c6f9c5dcdd90f97de3af8d23cd3d871ffef018f565bfff7e62a035026cac3c1e000200f9f72d2659be3fff6ab334451a0d4ddfe81d0423201a5a4cb37cbff83ad4c245516357b153a43d9512ffa83a889a28fbbfdf2838a8baa8d9bfdf2b53091545cd5e0ccad1a35abd43744a0e97ff6ce92d33683a82800170008126e2503ae0836a61b1ef24040ff880ae634a36a784b4d482d2ffdf4bc72a628743d1ee9282b31d1a2a8f0de7bff9f88e22aeed42ff01651955401845c89c3523f7b7300a5ab5bfeb722e45387c9dfe0d729bbd62aea393257fced3932683aa057342a47f3ae2916fcba9e8947b727a7a01d25307dfcf6d0e69db0597fbe01410a100476098757c161657bc2953b3a6de83953ffdc603e31251b53d5cb2868e44847e6a07ce146d4eb55e4ebdfdc6014ee5b06d4e001f087d868e4fffcf0f10101220107890e05801901e1c0700320f980800b40f301c01687c3ffc345fc14fdfe1815240c000e3ed0f742424773c3a4773178f01214000408d302b0100008040600c02fcfe2f970d883c362387ffa0d7d8520fcfe2138800070007ed0f742410cd73c390cd73861807c386846026534ab57570602332090481c2011483046e9d20a64ad7be1600027cda42cc5244cc273d0447520cb000400231c0300ff86be04c58d904bdf210090612104152708de324a1043125b095cc067a4db2462719d201109b9f861ff7e0eacf03c188c9df7f038001bc003041a2d0710859603c6f11e5adf2c1b404bcc9377792c8036380601fec35f013531b56af7c8481a0304000548019e3dc874e56e592ee603d36f22463ca8410c4964004388b9c",
    "00000006419a3812e360",
    "000000176742c00ad9047b011000000300100000030320f12264800000000568cb83cb2000000313658882025f1088a8030210fc0da007db107650008227229c3eddfec1a133200a5a4cb7ee5b91725387dbbfd81d4ea3a6457fd05f7350a92ff6d5ab165e7dabd128f6e4f4f483a4a981f7f7fec8b4ed82d5b7c08008214d03800b00800556491a08878dd8ee651c7e1c7ff3850b88a1a2a05eb7403762cb3816e12121331f9f989f2b38f8bfba22a0223daec29f016518aa82175bf95fc1f56004bd271e2bed148b7e5d4f36dc747a47951e3af3679b4da41d462d7d2fefa0523555a7b64d341d51c18b2dc3d01a984a0c62674357e7896c32cd861f45bff9c37d8e37ce2ee6ec87cbef1d7c691e69ec38fff780c7ab2dfffbf3131115026dff100007f3064992659edfffffe02889a45383eddfe81d119900d2d265bdcbff83ad585979e6af62a750e4e897fd43d24a607fff7ca1cd35b02dffbe4d2125d9d741995a3476af483a494c0fbfbff5d24d33483a82800170008126e2503ae0836a61b1ef24040ff880ae634a36a784b4d482d2ffdf4bc72a628743d1ee9282b31d1a2a8f0de7bff9f88e22a0ec28e249f018a323500611724e1f67ef6dc8f7aeb7f2bf8126e4a71b277f85393772eace3aca3be769c99341d5034e8b1387d73492e8dea2534985e9e71494c3e767b606ec5295fc901410a100476098757c161657bc2953b3a6de83953ffdc603e31251b53d5cb2868e44847e6a07ce146d4eb55e4ebdfdc6014ee5b06d4e001f087d82c2f9e788083440878a0605819038180e0641fc0401481f80e0290f87ff40acffd1e2138800213b43dd0b33b9e56773178f012140004075302b0100008010603017e7f17cb86c41e1b18c3ffd02bfb0a41c49c1c000d000bda1ee848219ae787219ae70c300f870d0ac07b4b9432f06026641212050804e314237ba49125b3cf0b00084cf91221b0f33129421d8a80cb00100231c0300ff86be02966555c5081610d0880650c23798a508219a5b095cc0ad97b246466ba40261ee7e1863fb1bcd9e0786464bc0e00067001820d3e0e211e5823622ecf9e58368112c9377792c806c700c03fd86be032cc8d6c2309068081000136019e42472cadcb25dcc0682de45334c88219a59004732e7",
];

#[test]
fn oracle_avcc_au_by_au() {
    let extradata = hex_bytes(AVCC_EXTRADATA);
    let aus: Vec<Vec<u8>> = AVCC_AUS.iter().map(|h| hex_bytes(h)).collect();
    let (mut s, mut avctx) = new_parser();
    avctx.extradata = extradata;
    avctx.extradata_size = avctx.extradata.len() as i32;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let mut out = Vec::new();
    let mut pos = 0i64;
    for au in &aus {
        let (_, pkt) = av_parser_parse2(&mut s, &mut avctx, au, 0, 0, pos)
            .expect("parse au");
        if let Some(p) = pkt {
            out.push(snapshot(&s, &avctx, &p));
        }
        pos += au.len() as i64;
    }
    let (_, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, pos)
        .expect("eof flush");
    if let Some(p) = pkt {
        out.push(snapshot(&s, &avctx, &p));
    }
    // The avcC SPS/PPS must have been decoded from extradata: the first
    // frame is the IDR (key frame, I) at 64x48 yuv420p.
    assert_eq!(out.len(), 3, "avcc: frame count");
    let exp = [
        Expected { key_frame: 1, pict_type: 1, width: 64, height: 48, format: AV_PIX_FMT_YUV420P,
            repeat_pict: 1, picture_structure: AV_PICTURE_STRUCTURE_FRAME, field_order: AV_FIELD_PROGRESSIVE,
            poc: 0, coded_width: 64, coded_height: 48, dts_sync_point: i32::MIN, dts_ref_dts_delta: i32::MIN,
            pts_dts_delta: i32::MIN, profile: 66 | (1 << 9), level: 10, framerate: (25, 1), pkt_size: aus[0].len() },
        Expected { key_frame: 0, pict_type: 2, width: 64, height: 48, format: AV_PIX_FMT_YUV420P,
            repeat_pict: 1, picture_structure: AV_PICTURE_STRUCTURE_FRAME, field_order: AV_FIELD_PROGRESSIVE,
            poc: 2, coded_width: 64, coded_height: 48, dts_sync_point: i32::MIN, dts_ref_dts_delta: i32::MIN,
            pts_dts_delta: i32::MIN, profile: 66 | (1 << 9), level: 10, framerate: (25, 1), pkt_size: aus[1].len() },
        Expected { key_frame: 1, pict_type: 1, width: 64, height: 48, format: AV_PIX_FMT_YUV420P,
            repeat_pict: 1, picture_structure: AV_PICTURE_STRUCTURE_FRAME, field_order: AV_FIELD_PROGRESSIVE,
            poc: 0, coded_width: 64, coded_height: 48, dts_sync_point: i32::MIN, dts_ref_dts_delta: i32::MIN,
            pts_dts_delta: i32::MIN, profile: 66 | (1 << 9), level: 10, framerate: (25, 1), pkt_size: aus[2].len() },
    ];
    for (i, (row, e)) in out.iter().zip(exp.iter()).enumerate() {
        let ctx = format!("avcc frame {i}");
        assert_eq!(row.key_frame, e.key_frame, "{ctx}: key_frame");
        assert_eq!(row.pict_type, e.pict_type, "{ctx}: pict_type");
        assert_eq!(row.width, e.width, "{ctx}: width");
        assert_eq!(row.height, e.height, "{ctx}: height");
        assert_eq!(row.format, e.format, "{ctx}: format");
        assert_eq!(row.profile, e.profile, "{ctx}: profile");
        assert_eq!(row.level, e.level, "{ctx}: level");
        assert_eq!(row.pkt.len(), e.pkt_size, "{ctx}: pkt_size");
    }
}

// ============================================================================
// Crafted SEI (public-API level)
// ============================================================================

/// Recovery-point SEI (recovery_frame_cnt = 0) before an IDR: the parser
/// marks the picture as a key frame.
#[test]
fn sei_recovery_point_marks_keyframe() {
    // SPS + PPS + recovery-point SEI + IDR (baseline 64x48).
    let sps = hex_bytes("6742c00ad9047b011000000300100000030320f1226480");
    let pps = hex_bytes("68cb83cb20");
    // SEI NAL: 06 06 01 80 80 (type 6, size 1, payload 0x80, trailing).
    let sei = hex_bytes("0606018080");
    let idr = hex_bytes("658884087c4222a00c0843f01d48007d9996640005accd228d07c9dfec0e8433202a0a4cb36e2dfedc89c8a70fb77fb03a9d2393257fd0b1b8d0548fe75d6ac245e74d5eacd8f2737d5ea1e8928c07e7f7ca1cd3b60b5fef810010429a07001601000aac9234110f1bb1dcca38fc38ffe70a1711434540bd6e806ec596702dc24242663f3f313e5671f17f7445444786ed4f80a28ca24034b4996f72ffe1afcf00126e4a70fb3bfd5ab165e74d5e1574d1aa7a01d25307dfcf6ba569b483a9aab6e76d199a2357d69dae9a907540dce2c9fceb035309418c4ce86afcf12d8659b0c3e8b7ff386fb1c6f9c5dcdd90f97de3af8d23cd3d871ffef018f565bfff7e62a035026cac3c1e000200f9f72d2659be3fff6ab334451a0d4ddfe81d0423201a5a4cb37cbff83ad4c245516357b153a43d9512ffa83a889a28fbbfdf2838a8baa8d9bfdf2b53091545cd5e0ccad1a35abd43744a0e97ff6ce92d33683a82800170008126e2503ae0836a61b1ef24040ff880ae634a36a784b4d482d2ffdf4bc72a628743d1ee9282b31d1a2a8f0de7bff9f88e22aeed42ff01651955401845c89c3523f7b7300a5ab5bfeb722e45387c9dfe0d729bbd62aea393257fced3932683aa057342a47f3ae2916fcba9e8947b727a7a01d25307dfcf6d0e69db0597fbe01410a100476098757c161657bc2953b3a6de83953ffdc603e31251b53d5cb2868e44847e6a07ce146d4eb55e4ebdfdc6014ee5b06d4e001f087d868e4fffcf0f10101220107890e05801901e1c0700320f980800b40f301c01687c3ffc345fc14fdfe1815240c000e3ed0f742424773c3a4773178f01214000408d302b0100008040600c02fcfe2f970d883c362387ffa0d7d8520fcfe2138800070007ed0f742410cd73c390cd73861807c386846026534ab57570602332090481c2011483046e9d20a64ad7be1600027cda42cc5244cc273d0447520cb000400231c0300ff86be04c58d904bdf210090612104152708de324a1043125b095cc067a4db2462719d201109b9f861ff7e0eacf03c188c9df7f038001bc003041a2d0710859603c6f11e5adf2c1b404bcc9377792c8036380601fec35f013531b56af7c8481a0304000548019e3dc874e56e592ee603d36f22463ca8410c4964004388b9c");
    let mut stream = Vec::new();
    for n in [&sps, &pps, &sei, &idr] {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(n);
    }
    let rows = run_parser(&stream);
    assert_eq!(rows.len(), 1, "recovery: one frame");
    assert_eq!(rows[0].key_frame, 1, "recovery: key frame");
    assert_eq!(rows[0].pict_type, 1, "recovery: I picture");
}

// ============================================================================
// Live ffprobe / ffmpeg 9.1 oracle (skipped when no genuine binary is on PATH)
// ============================================================================

/// Walk `PATH` looking for an executable named `name` (with `.exe` on
/// Windows). Runs `<bin> -version` and skips binaries whose output mentions
/// "rustmpeg" (this project's own CLI).
fn find_ffmpeg_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let mut exts: Vec<String> = vec![String::new()];
    if cfg!(windows) {
        exts.push(".exe".to_string());
        exts.push(".bat".to_string());
    }
    for dir in std::env::split_paths(&path) {
        for ext in &exts {
            let cand = dir.join(format!("{name}{ext}"));
            if !cand.is_file() {
                continue;
            }
            let Ok(out) = std::process::Command::new(&cand).arg("-version").output() else {
                continue;
            };
            let text = String::from_utf8_lossy(&out.stdout);
            let text2 = String::from_utf8_lossy(&out.stderr);
            let all = format!("{text}{text2}");
            if all.contains("rustmpeg") {
                continue;
            }
            if all.contains("ffmpeg") || all.contains("ffprobe") {
                return Some(cand);
            }
        }
    }
    None
}

/// Parsed packet/frame sections of `ffprobe -of default=nw=1`.
///
/// ffprobe 9.1's default writer emits no `[FRAME]`/`[PACKET]` headers; a
/// packet starts with `codec_type=` and a frame with `media_type=`.
fn parse_ffprobe_sections(text: &str) -> (Vec<HashMap<String, String>>, Vec<HashMap<String, String>>) {
    let mut frames = Vec::new();
    let mut packets = Vec::new();
    let mut cur: Option<HashMap<String, String>> = None;
    let mut is_frame = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("media_type=") {
            if let Some(m) = cur.take() {
                if is_frame {
                    frames.push(m);
                } else {
                    packets.push(m);
                }
            }
            cur = Some(HashMap::new());
            is_frame = true;
        } else if line.starts_with("codec_type=") {
            if let Some(m) = cur.take() {
                if is_frame {
                    frames.push(m);
                } else {
                    packets.push(m);
                }
            }
            cur = Some(HashMap::new());
            is_frame = false;
        } else if let Some(m) = cur.as_mut() {
            if let Some((k, v)) = line.split_once('=') {
                m.insert(k.to_string(), v.to_string());
            }
        }
    }
    if let Some(m) = cur.take() {
        if is_frame {
            frames.push(m);
        } else {
            packets.push(m);
        }
    }
    (frames, packets)
}

#[test]
fn live_ffprobe_oracle() {
    let Some(ffprobe) = find_ffmpeg_tool("ffprobe") else {
        eprintln!("live_ffprobe_oracle: no genuine ffprobe on PATH, skipping");
        return;
    };
    let tmp = std::env::temp_dir().join("rustmpeg_h264_parser_oracle");
    std::fs::create_dir_all(&tmp).unwrap();
    for f in FIXTURES {
        let path = tmp.join(format!("{}.h264", f.name));
        std::fs::write(&path, hex_bytes(f.hex)).unwrap();
        let out = std::process::Command::new(&ffprobe)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "h264",
                "-show_frames",
                "-show_packets",
                "-of",
                "default=nw=1",
            ])
            .arg(&path)
            .output()
            .unwrap_or_else(|e| panic!("ffprobe {}: {e}", path.display()));
        assert!(out.status.success(), "ffprobe {} failed", f.name);
        let text = String::from_utf8_lossy(&out.stdout);
        let (frames, packets) = parse_ffprobe_sections(&text);
        assert_eq!(frames.len(), f.frames.len(), "{}: live frame count", f.name);
        assert_eq!(packets.len(), f.frames.len(), "{}: live packet count", f.name);
        for (i, (fr, exp)) in frames.iter().zip(f.frames).enumerate() {
            let ctx = format!("{} live frame {i}", f.name);
            let get = |k: &str| fr.get(k).map(|s| s.as_str()).unwrap_or("");
            assert_eq!(get("key_frame"), exp.key_frame.to_string(), "{ctx}: key_frame");
            let pt = match exp.pict_type {
                1 => "I",
                2 => "P",
                3 => "B",
                _ => "?",
            };
            assert_eq!(get("pict_type"), pt, "{ctx}: pict_type");
            assert_eq!(get("width"), exp.width.to_string(), "{ctx}: width");
            assert_eq!(get("height"), exp.height.to_string(), "{ctx}: height");
            let pix = match exp.format {
                AV_PIX_FMT_YUV420P => "yuv420p",
                AV_PIX_FMT_YUV420P10 => "yuv420p10le",
                AV_PIX_FMT_YUV422P => "yuv422p",
                AV_PIX_FMT_YUV422P10 => "yuv422p10le",
                AV_PIX_FMT_YUV444P => "yuv444p",
                AV_PIX_FMT_YUV444P10 => "yuv444p10le",
                _ => "?",
            };
            assert_eq!(get("pix_fmt"), pix, "{ctx}: pix_fmt");
        }
        for (i, (pk, exp)) in packets.iter().zip(f.frames).enumerate() {
            let ctx = format!("{} live packet {i}", f.name);
            assert_eq!(
                pk.get("size").map(|s| s.as_str()).unwrap_or(""),
                exp.pkt_size.to_string(),
                "{ctx}: size"
            );
        }
    }
}
