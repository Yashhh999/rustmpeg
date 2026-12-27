//! Oracle differential for the AVS2 parser (`libavcodec/avs2_parser.c`,
//! FFmpeg release/9.1) against the system FFmpeg 9.1 tools.
//!
//! # Fixtures
//!
//! * `main_*` — real AVS2 elementary streams produced by the system ffmpeg
//!   `libxavs2` encoder (`-f avs2` raw muxer) at four frame rates
//!   (25, 30000/1001, 50, 60000/1001) and dimensions (including 322x242,
//!   which exercises `FFALIGN(width, 8)`).
//! * `synth_*` — hand-built streams covering the main10 profile
//!   (0x22, extra `encoding_precision` read), `low_delay = 1`, reserved
//!   frame-rate codes (0/14/15), 16383x16 `FFALIGN` edge, a sequence header
//!   that straddles into the next unit (15-byte reader window), a truncated
//!   sequence header at EOF (`buf_size < 15` early return), user-data /
//!   extension / sequence-end codes, the inter-pic `pic_code_type` matrix,
//!   start-code splits and truncation.
//!
//! # Oracles
//!
//! Captured from the system tools during development (Gyan 9.1 full build)
//! and asserted unconditionally:
//! * packet sizes / positions / key flags — `ffprobe -f avs2 -show_packets`;
//! * sequence-header fields — the C parser's own `AV_LOG_DEBUG` line
//!   (`AVS2 parse seq HDR: ...`) via `ffmpeg -v debug`;
//! * per-packet Adler-32 — `ffmpeg -c copy -f framecrc`.
//!
//! Live differential (skipped when the system tool is absent or is this
//! workspace's own rustmpeg build): the same three commands are re-run and
//! compared against the port.
//!
//! # Notes
//!
//! * The raw demuxer flags a packet as key iff the parser's `key_frame` is
//!   *nonzero* (C truthiness), so the unset `-1` also flags key — verified
//!   against ffprobe for the no-start-code fixture.
//! * `profile`/`level`/`chroma`/`sample_precision`/`encoding_precision`/
//!   `aspect_ratio` only feed the C debug log (they are not parser state).
//!   `captured_oracle_seq_bit_layout` re-extracts all 94 header bits with an
//!   independent bit reader and compares every field against the captured C
//!   log, so the whole bit layout is checked; the main10 fixture
//!   additionally proves the `encoding_precision` read shifts the following
//!   fields correctly.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS2};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, ParserImpl, ParserRegistry, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_video::avs2_parser::Avs2Parser;
use rustmpeg_util::{av_adler32_update, AVRational};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

/// `picture_type` values (libavutil/frame.h).
const PT_I: i32 = 1;
const PT_P: i32 = 2;
const PT_B: i32 = 3;
const PT_S: i32 = 4;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const FIXTURES: &[(&str, &str)] = &[
    ("main_320x240_25", include_str!("avs2/main_320x240_25.hex")),
    ("main_352x288_2997", include_str!("avs2/main_352x288_2997.hex")),
    ("main_322x242_50", include_str!("avs2/main_322x242_50.hex")),
    ("main_176x144_5994", include_str!("avs2/main_176x144_5994.hex")),
    ("synth_main10", include_str!("avs2/synth_main10.hex")),
    ("synth_lowdelay", include_str!("avs2/synth_lowdelay.hex")),
    ("synth_bigdim", include_str!("avs2/synth_bigdim.hex")),
    ("synth_fr14", include_str!("avs2/synth_fr14.hex")),
    ("synth_fr15", include_str!("avs2/synth_fr15.hex")),
    ("synth_short_seq", include_str!("avs2/synth_short_seq.hex")),
    ("synth_short_seq_eof", include_str!("avs2/synth_short_seq_eof.hex")),
    ("synth_garbage", include_str!("avs2/synth_garbage.hex")),
    ("synth_trunc", include_str!("avs2/synth_trunc.hex")),
    ("synth_empty", include_str!("avs2/synth_empty.hex")),
    ("synth_ones", include_str!("avs2/synth_ones.hex")),
    ("synth_split", include_str!("avs2/synth_split.hex")),
    ("synth_pictypes", include_str!("avs2/synth_pictypes.hex")),
];

fn hex_decode(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn fixture(name: &str) -> Vec<u8> {
    let (_, hex) = FIXTURES
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("unknown fixture {name}"));
    hex_decode(hex)
}

// ---------------------------------------------------------------------------
// Captured C-oracle data (system FFmpeg 9.1, Gyan full build)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SeqHdr {
    profile: u32,
    level: u32,
    width: i32,
    height: i32,
    chroma: u32,
    sample_precision: u32,
    encoding_precision: u32,
    aspect: u32,
    framerate: AVRational,
    low_delay: u32,
}

struct Captured {
    name: &'static str,
    len: usize,
    sizes: &'static [usize],
    pos: &'static [usize],
    key: &'static [bool],
    /// C parser debug log (`ffmpeg -v debug`), None when nothing was logged.
    seq: Option<SeqHdr>,
    /// Per-packet Adler-32 (`ffmpeg -f framecrc`), real fixtures only.
    adler: Option<&'static [u32]>,
}

const CAPTURED: &[Captured] = &[
    Captured { name: "main_320x240_25", len: 4706, sizes: &[3097, 758, 58, 28, 25, 26, 29, 27, 31, 540, 29, 29, 29], pos: &[0, 3097, 3855, 3913, 3941, 3966, 3992, 4021, 4048, 4079, 4619, 4648, 4677], key: &[true, false, false, false, false, false, false, false, false, false, false, false, false], seq: Some(SeqHdr { profile: 32, level: 20, width: 320, height: 240, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(25, 1), low_delay: 0 }), adler: Some(&[319351201u32, 2923390710u32, 1570182981u32, 2131822701u32, 1377830353u32, 1753155482u32, 2180319337u32, 2168850842u32, 2693663496u32, 1782185854u32, 2117535742u32, 2368735687u32, 2111834372u32]) },
    Captured { name: "main_352x288_2997", len: 4173, sizes: &[3744, 348, 31, 25, 25], pos: &[0, 3744, 4092, 4123, 4148], key: &[true, false, false, false, false], seq: Some(SeqHdr { profile: 32, level: 20, width: 352, height: 288, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(30000, 1001), low_delay: 0 }), adler: Some(&[2465942513u32, 2608636946u32, 2499152474u32, 1716258604u32, 1539507849u32]) },
    Captured { name: "main_322x242_50", len: 4348, sizes: &[3584, 463, 27, 27, 25, 24, 25, 24, 24, 125], pos: &[0, 3584, 4047, 4074, 4101, 4126, 4150, 4175, 4199, 4223], key: &[true, false, false, false, false, false, false, false, false, false], seq: Some(SeqHdr { profile: 32, level: 20, width: 322, height: 242, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(50, 1), low_delay: 0 }), adler: Some(&[3715359785u32, 26469155u32, 1789068959u32, 1962936199u32, 1382483454u32, 1495795387u32, 1601111739u32, 1680344955u32, 1529874148u32, 3336649274u32]) },
    Captured { name: "main_176x144_5994", len: 2533, sizes: &[2166, 194, 26, 26, 25, 24, 24, 24, 24], pos: &[0, 2166, 2360, 2386, 2412, 2437, 2461, 2485, 2509], key: &[true, false, false, false, false, false, false, false, false], seq: Some(SeqHdr { profile: 32, level: 20, width: 176, height: 144, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(60000, 1001), low_delay: 0 }), adler: Some(&[3296928692u32, 4139145198u32, 1701185345u32, 1865877503u32, 1401554543u32, 1514866476u32, 1517422387u32, 1699416044u32, 1548945237u32]) },
    Captured { name: "synth_main10", len: 64, sizes: &[28, 12, 12, 12], pos: &[0, 28, 40, 52], key: &[true, false, false, false], seq: Some(SeqHdr { profile: 34, level: 20, width: 1920, height: 1080, chroma: 1, sample_precision: 10, encoding_precision: 10, aspect: 1, framerate: AVRational::new(25, 1), low_delay: 0 }), adler: None },
    Captured { name: "synth_lowdelay", len: 24, sizes: &[24], pos: &[0], key: &[true], seq: Some(SeqHdr { profile: 32, level: 20, width: 1, height: 1, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(0, 0), low_delay: 1 }), adler: None },
    Captured { name: "synth_bigdim", len: 24, sizes: &[24], pos: &[0], key: &[true], seq: Some(SeqHdr { profile: 32, level: 20, width: 16383, height: 16, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(25, 1), low_delay: 0 }), adler: None },
    Captured { name: "synth_fr14", len: 24, sizes: &[24], pos: &[0], key: &[true], seq: Some(SeqHdr { profile: 32, level: 20, width: 64, height: 48, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(0, 0), low_delay: 0 }), adler: None },
    Captured { name: "synth_fr15", len: 24, sizes: &[24], pos: &[0], key: &[true], seq: Some(SeqHdr { profile: 32, level: 20, width: 64, height: 48, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(0, 0), low_delay: 0 }), adler: None },
    Captured { name: "synth_short_seq", len: 19, sizes: &[19], pos: &[0], key: &[true], seq: Some(SeqHdr { profile: 32, level: 20, width: 256, height: 0, chroma: 1, sample_precision: 0, encoding_precision: 8, aspect: 9, framerate: AVRational::new(120, 1), low_delay: 0 }), adler: None },
    Captured { name: "synth_short_seq_eof", len: 15, sizes: &[8, 7], pos: &[0, 8], key: &[true, true], seq: None, adler: None },
    Captured { name: "synth_garbage", len: 72, sizes: &[44, 16, 12], pos: &[0, 44, 60], key: &[true, false, false], seq: Some(SeqHdr { profile: 32, level: 20, width: 64, height: 48, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(25, 1), low_delay: 0 }), adler: None },
    Captured { name: "synth_trunc", len: 6, sizes: &[6], pos: &[0], key: &[true], seq: None, adler: None },
    Captured { name: "synth_empty", len: 0, sizes: &[], pos: &[], key: &[], seq: None, adler: None },
    Captured { name: "synth_ones", len: 7, sizes: &[7], pos: &[0], key: &[true], seq: None, adler: None },
    Captured { name: "synth_split", len: 66, sizes: &[25, 10, 11, 12, 8], pos: &[0, 25, 35, 46, 58], key: &[true, true, true, true, true], seq: Some(SeqHdr { profile: 32, level: 20, width: 64, height: 48, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(25, 1), low_delay: 0 }), adler: None },
    Captured { name: "synth_pictypes", len: 92, sizes: &[12, 28, 12, 12, 12, 7, 9], pos: &[0, 12, 40, 52, 64, 76, 83], key: &[true, true, false, false, false, false, false], seq: Some(SeqHdr { profile: 32, level: 20, width: 64, height: 48, chroma: 1, sample_precision: 8, encoding_precision: 8, aspect: 1, framerate: AVRational::new(25, 1), low_delay: 0 }), adler: None },
];

// ---------------------------------------------------------------------------
// Our parser driver
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ParsedPkt {
    data: Vec<u8>,
    key_frame: i32,
    pict_type: i32,
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
    framerate: AVRational,
    has_b_frames: i32,
}

/// Feed explicit chunks through `av_parser_parse2` (honouring the returned
/// index, including the negative-index re-feed) plus the EOF flush.
fn parse_chunks(chunks: &[&[u8]]) -> Vec<ParsedPkt> {
    let mut reg = ParserRegistry::new();
    reg.register(Avs2Parser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_AVS2).expect("avs2 parser");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AVS2;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    let mut out = Vec::new();
    let mut pos_total = 0i64;
    for chunk in chunks {
        let mut cpos = 0usize;
        let mut guard = 0usize;
        loop {
            guard += 1;
            assert!(guard < 1000, "parse loop did not converge");
            let (index, pkt) = av_parser_parse2(
                &mut s,
                &mut avctx,
                &chunk[cpos..],
                0,
                0,
                pos_total + cpos as i64,
            )
            .expect("av_parser_parse2");
            let has_pkt = pkt.is_some();
            if let Some(p) = pkt {
                out.push(ParsedPkt {
                    data: p.data().to_vec(),
                    key_frame: s.key_frame,
                    pict_type: s.pict_type,
                    width: s.width,
                    height: s.height,
                    coded_width: s.coded_width,
                    coded_height: s.coded_height,
                    framerate: avctx.framerate(),
                    has_b_frames: avctx.has_b_frames(),
                });
            }
            if index > 0 {
                cpos += index as usize;
            } else if !has_pkt {
                break;
            }
            if cpos >= chunk.len() {
                break;
            }
        }
        pos_total += chunk.len() as i64;
    }
    for _ in 0..4 {
        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, pos_total).expect("av_parser_parse2");
        let has_pkt = pkt.is_some();
        if let Some(p) = pkt {
            out.push(ParsedPkt {
                data: p.data().to_vec(),
                key_frame: s.key_frame,
                pict_type: s.pict_type,
                width: s.width,
                height: s.height,
                coded_width: s.coded_width,
                coded_height: s.coded_height,
                framerate: avctx.framerate(),
                has_b_frames: avctx.has_b_frames(),
            });
        }
        if index > 0 || !has_pkt {
            break;
        }
    }
    out
}

/// Feed `data` through `av_parser_parse2` in `chunk`-sized pieces plus the
/// EOF flush. Mirrors how a demuxer drives the C parser.
fn parse_all(data: &[u8], chunk: usize) -> Vec<ParsedPkt> {
    let chunks: Vec<&[u8]> = data.chunks(chunk.max(1)).collect();
    parse_chunks(&chunks)
}

/// `FFALIGN(x, 8)`.
const fn ffalign8(x: i32) -> i32 {
    (x + 7) & !7
}

/// Compare a parsed packet list against the captured C oracle.
fn check_against_captured(c: &Captured, got: &[ParsedPkt], ctx: &str) {
    let sizes: Vec<usize> = got.iter().map(|p| p.data.len()).collect();
    assert_eq!(sizes, c.sizes, "{} sizes ({ctx})", c.name);
    let mut pos = 0usize;
    for (p, &want_pos) in got.iter().zip(c.pos.iter()) {
        assert_eq!(pos, want_pos, "{} pos ({ctx})", c.name);
        pos += p.data.len();
    }
    // The raw demuxer flags key iff key_frame is nonzero (C truthiness).
    let keys: Vec<bool> = got.iter().map(|p| p.key_frame != 0).collect();
    assert_eq!(keys, c.key, "{} key ({ctx})", c.name);
}

// ---------------------------------------------------------------------------
// Captured-oracle tests (run without any external tool)
// ---------------------------------------------------------------------------

#[test]
fn captured_oracle_packetization() {
    for c in CAPTURED {
        let data = fixture(c.name);
        assert_eq!(data.len(), c.len, "{} fixture length", c.name);
        for chunk in [c.len.max(1), 1, 2, 3, 7, 13, 64, 1000] {
            let got = parse_all(&data, chunk);
            check_against_captured(c, &got, &format!("chunk {chunk}"));
        }
    }
}

#[test]
fn captured_oracle_seq_headers() {
    for c in CAPTURED {
        let Some(want) = c.seq else {
            continue;
        };
        let data = fixture(c.name);
        let got = parse_all(&data, c.len.max(1));
        // The sequence header is parsed on the packet that starts with the
        // B0 start code (it is not necessarily the first packet: a leading
        // I picture puts the header in the second frame).
        let p = got
            .iter()
            .find(|p| p.data.starts_with(&[0, 0, 1, 0xB0]))
            .unwrap_or_else(|| panic!("{} no B0 packet", c.name));
        assert_eq!(p.key_frame, 1, "{} key_frame", c.name);
        assert_eq!(p.pict_type, PT_I, "{} pict_type", c.name);
        assert_eq!(p.width, want.width, "{} width", c.name);
        assert_eq!(p.height, want.height, "{} height", c.name);
        assert_eq!(p.coded_width, ffalign8(want.width), "{} coded_width", c.name);
        assert_eq!(p.coded_height, ffalign8(want.height), "{} coded_height", c.name);
        assert_eq!(p.framerate, want.framerate, "{} framerate", c.name);
        let want_b = i32::from(want.low_delay == 0);
        assert_eq!(p.has_b_frames, want_b, "{} has_b_frames", c.name);
    }
}

#[test]
fn captured_oracle_framecrc() {
    for c in CAPTURED {
        let Some(adler) = c.adler else {
            continue;
        };
        let data = fixture(c.name);
        let got = parse_all(&data, c.len.max(1));
        assert_eq!(got.len(), adler.len(), "{} packet count", c.name);
        for (p, &want) in got.iter().zip(adler.iter()) {
            assert_eq!(
                av_adler32_update(0, &p.data),
                want,
                "{} adler32",
                c.name
            );
        }
    }
}

#[test]
fn captured_oracle_packet_bytes() {
    // Every packet must be an exact slice of the elementary stream.
    for c in CAPTURED {
        let data = fixture(c.name);
        let got = parse_all(&data, c.len.max(1));
        let mut off = 0usize;
        for p in &got {
            assert_eq!(p.data, data[off..off + p.data.len()], "{} slice", c.name);
            off += p.data.len();
        }
        assert_eq!(off, data.len(), "{} total", c.name);
    }
}

// ---------------------------------------------------------------------------
// Live system-tool oracles
// ---------------------------------------------------------------------------

/// Resolve the *system* tool: `cargo test` puts the workspace target
/// directory on PATH and this workspace builds its own ffmpeg/ffprobe
/// there. Candidates are filtered by their `-version` banner (skip anything
/// mentioning "rustmpeg").
fn system_tool(name: &str) -> Option<OsString> {
    if let Some(p) = std::env::var_os(name.to_uppercase()) {
        return Some(p);
    }
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(&exe_name);
        let in_target = candidate.components().any(|c| c.as_os_str() == "target");
        if in_target || !candidate.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&candidate).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success() && !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
            return Some(candidate.into_os_string());
        }
    }
    None
}

fn temp_dir(tag: &str) -> PathBuf {
    // Per-test subdirectory: cargo runs tests in parallel and each test
    // removes its directory at the end.
    let d = std::env::temp_dir().join(format!(
        "rustmpeg_avs2_oracle_{}_{}",
        std::process::id(),
        tag
    ));
    std::fs::create_dir_all(&d).expect("create temp dir");
    d
}

/// Parse the C parser's `AVS2 parse seq HDR: ...` debug line.
fn parse_seq_log(line: &str) -> SeqHdr {
    let rest = line
        .split("AVS2 parse seq HDR: ")
        .nth(1)
        .unwrap_or_else(|| panic!("bad seq log line: {line}"));
    let parts: Vec<&str> = rest.split(", ").collect();
    let get = |prefix: &str, i: usize| -> &str {
        parts[i]
            .strip_prefix(prefix)
            .unwrap_or_else(|| panic!("bad seq log field {i}: {line}"))
    };
    let profile = u32::from_str_radix(get("profile ", 0), 16).unwrap();
    let level = u32::from_str_radix(get("level ", 1), 16).unwrap();
    let width = get("width ", 2).parse::<i32>().unwrap();
    let height = get("height ", 3).parse::<i32>().unwrap();
    let chroma = get("chroma ", 4).parse::<u32>().unwrap();
    let sample_precision = get("sample_precision ", 5)
        .strip_suffix(" bits")
        .unwrap()
        .parse::<u32>()
        .unwrap();
    let encoding_precision = get("encoding_precision ", 6)
        .strip_suffix(" bits")
        .unwrap()
        .parse::<u32>()
        .unwrap();
    let aspect = u32::from_str_radix(get("aspect_ratio 0x", 7), 16).unwrap();
    let (frn, frd) = get("framerate ", 8)
        .split_once('/')
        .unwrap_or_else(|| panic!("bad framerate: {line}"));
    let low_delay = get("low_delay ", 9).parse::<u32>().unwrap();
    SeqHdr {
        profile,
        level,
        width,
        height,
        chroma,
        sample_precision,
        encoding_precision,
        aspect,
        framerate: AVRational::new(frn.parse().unwrap(), frd.parse().unwrap()),
        low_delay,
    }
}

fn check_seq_against_log(p: &ParsedPkt, want: &SeqHdr, name: &str) {
    assert_eq!(p.key_frame, 1, "{name} key_frame");
    assert_eq!(p.pict_type, PT_I, "{name} pict_type");
    assert_eq!(p.width, want.width, "{name} width");
    assert_eq!(p.height, want.height, "{name} height");
    assert_eq!(p.coded_width, ffalign8(want.width), "{name} coded_width");
    assert_eq!(p.coded_height, ffalign8(want.height), "{name} coded_height");
    assert_eq!(p.framerate, want.framerate, "{name} framerate");
    let want_b = i32::from(want.low_delay == 0);
    assert_eq!(p.has_b_frames, want_b, "{name} has_b_frames");
}

/// `ff_avs2_frame_rate_tab` (libavcodec/avs2.c), duplicated here for the
/// independent bit-layout check.
const FR_TABLE: [(i32, i32); 16] = [
    (0, 0), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1),
    (50, 1), (60000, 1001), (60, 1), (100, 1), (120, 1), (200, 1),
    (240, 1), (300, 1), (0, 0), (0, 0),
];

/// `precision[8]` (avs2_parser.c): the C debug log prints
/// `precision[sample_precision]`, not the raw 3-bit field.
const PRECISION: [u32; 8] = [0, 8, 10, 0, 0, 0, 0, 0];

/// Independent big-endian bit extraction of the 94-bit AVS2 sequence
/// header. Verifies the fields that only feed the C debug log
/// (chroma / sample_precision / encoding_precision / aspect_ratio) so the
/// whole bit layout is checked, not just the state-visible ones. Values are
/// returned in the C log's representation (precision table applied).
fn extract_seq_fields(payload: &[u8]) -> SeqHdr {
    let mut pos = 0usize;
    let mut get = |n: u32| -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = payload.get(pos / 8).copied().unwrap_or(0);
            v = (v << 1) | u32::from((byte >> (7 - pos % 8)) & 1);
            pos += 1;
        }
        v
    };
    let profile = get(8);
    let level = get(8);
    let _progressive = get(1);
    let _field_coded = get(1);
    let width = get(14) as i32;
    let height = get(14) as i32;
    let chroma = get(2);
    let sample_precision = PRECISION[get(3) as usize];
    let encoding_precision = if profile == 0x22 {
        PRECISION[get(3) as usize]
    } else {
        PRECISION[1]
    };
    let aspect = get(4);
    let fr_code = get(4);
    let _bit_rate_lower = get(18);
    let _marker = get(1);
    let _bit_rate_upper = get(12);
    let low_delay = get(1);
    let (frn, frd) = FR_TABLE[fr_code as usize];
    SeqHdr {
        profile,
        level,
        width,
        height,
        chroma,
        sample_precision,
        encoding_precision,
        aspect,
        framerate: AVRational::new(frn, frd),
        low_delay,
    }
}

#[test]
fn captured_oracle_seq_bit_layout() {
    // The independent extraction must reproduce the C parser's debug-log
    // values for every field, including the ones that only feed the log.
    for c in CAPTURED {
        let Some(want) = c.seq else {
            continue;
        };
        let data = fixture(c.name);
        let got = parse_all(&data, c.len.max(1));
        let p = got
            .iter()
            .find(|p| p.data.starts_with(&[0, 0, 1, 0xB0]))
            .unwrap_or_else(|| panic!("{} no B0 packet", c.name));
        assert!(p.data.len() >= 4 + 15, "{} short B0 packet", c.name);
        let have = extract_seq_fields(&p.data[4..]);
        assert_eq!(
            (have.profile, have.level, have.width, have.height, have.chroma),
            (want.profile, want.level, want.width, want.height, want.chroma),
            "{} header",
            c.name
        );
        assert_eq!(
            (have.sample_precision, have.encoding_precision, have.aspect),
            (want.sample_precision, want.encoding_precision, want.aspect),
            "{} precisions",
            c.name
        );
        assert_eq!(have.framerate, want.framerate, "{} framerate", c.name);
        assert_eq!(have.low_delay, want.low_delay, "{} low_delay", c.name);
    }
}

#[test]
fn oracle_ffprobe_packetization() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("skipping oracle_ffprobe_packetization: system ffprobe not found");
        return;
    };
    let dir = temp_dir("ffprobe");
    for c in CAPTURED {
        let data = fixture(c.name);
        let path = dir.join(format!("{}.es", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffprobe)
            .args([
                "-v", "error", "-f", "avs2", "-show_packets",
                "-show_entries", "packet=size,pos,flags", "-of", "csv=p=0",
            ])
            .arg(&path)
            .output()
            .expect("spawn ffprobe");
        assert!(
            out.status.success(),
            "ffprobe {} failed: {}",
            c.name,
            String::from_utf8_lossy(&out.stderr)
        );
        let mut want_sizes = Vec::new();
        let mut want_pos = Vec::new();
        let mut want_key = Vec::new();
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 3, "ffprobe csv: {line}");
            want_sizes.push(cols[0].parse::<usize>().unwrap());
            want_pos.push(cols[1].parse::<usize>().unwrap());
            want_key.push(cols[2].contains('K'));
        }
        for chunk in [c.len.max(1), 1, 2, 3, 7, 13, 64, 1000] {
            let got = parse_all(&data, chunk);
            let sizes: Vec<usize> = got.iter().map(|p| p.data.len()).collect();
            assert_eq!(sizes, want_sizes, "{} ffprobe sizes (chunk {chunk})", c.name);
            let mut pos = 0usize;
            for (p, &wp) in got.iter().zip(want_pos.iter()) {
                assert_eq!(pos, wp, "{} ffprobe pos (chunk {chunk})", c.name);
                pos += p.data.len();
            }
            let keys: Vec<bool> = got.iter().map(|p| p.key_frame != 0).collect();
            assert_eq!(keys, want_key, "{} ffprobe key (chunk {chunk})", c.name);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oracle_ffmpeg_seq_header() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skipping oracle_ffmpeg_seq_header: system ffmpeg not found");
        return;
    };
    let dir = temp_dir("ffmpeg_seq");
    for c in CAPTURED {
        if c.seq.is_none() {
            continue;
        }
        let data = fixture(c.name);
        let path = dir.join(format!("{}.es", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "debug", "-f", "avs2", "-i"])
            .arg(&path)
            .args(["-f", "null", "-"])
            .output()
            .expect("spawn ffmpeg");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let line = stderr
            .lines()
            .find(|l| l.contains("AVS2 parse seq HDR: "))
            .unwrap_or_else(|| {
                panic!(
                    "no seq HDR log for {} (exit {}): {}",
                    c.name,
                    out.status,
                    stderr.lines().take(20).collect::<Vec<_>>().join("\n")
                )
            });
        let want = parse_seq_log(line);
        // The captured oracle must agree with the live tool.
        assert_eq!(
            (want.profile, want.level, want.width, want.height, want.framerate, want.low_delay),
            (
                c.seq.unwrap().profile,
                c.seq.unwrap().level,
                c.seq.unwrap().width,
                c.seq.unwrap().height,
                c.seq.unwrap().framerate,
                c.seq.unwrap().low_delay
            ),
            "{} live vs captured seq log",
            c.name
        );
        let got = parse_all(&data, c.len.max(1));
        let p = got
            .iter()
            .find(|p| p.data.starts_with(&[0, 0, 1, 0xB0]))
            .unwrap_or_else(|| panic!("{} no B0 packet", c.name));
        check_seq_against_log(p, &want, c.name);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oracle_framecrc_adler32() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skipping oracle_framecrc_adler32: system ffmpeg not found");
        return;
    };
    let dir = temp_dir("framecrc");
    for c in CAPTURED {
        let Some(captured) = c.adler else {
            continue; // real fixtures only (synthetic streams fail to decode)
        };
        let data = fixture(c.name);
        let path = dir.join(format!("{}.es", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "error", "-f", "avs2", "-i"])
            .arg(&path)
            .args(["-c", "copy", "-f", "framecrc", "-"])
            .output()
            .expect("spawn ffmpeg");
        assert!(
            out.status.success(),
            "framecrc {} failed: {}",
            c.name,
            String::from_utf8_lossy(&out.stderr)
        );
        let mut want = Vec::new();
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            // stream, dts, pts, duration, size, 0xadler [, F=0x..]
            assert!(cols.len() >= 6, "framecrc line: {line}");
            want.push((cols[4].parse::<usize>().unwrap(), u32::from_str_radix(cols[5].trim_start_matches("0x"), 16).unwrap()));
        }
        assert_eq!(want.len(), captured.len(), "{} framecrc count", c.name);
        let got = parse_all(&data, c.len.max(1));
        assert_eq!(got.len(), want.len(), "{} packet count", c.name);
        for (p, &(size, adler)) in got.iter().zip(want.iter()) {
            assert_eq!(p.data.len(), size, "{} framecrc size", c.name);
            assert_eq!(av_adler32_update(0, &p.data), adler, "{} framecrc adler", c.name);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Port-level tests (no external tool)
// ---------------------------------------------------------------------------

#[test]
fn descriptor_and_codec_id() {
    let d = Avs2Parser::descriptor();
    assert_eq!(d.name, "avs2");
    assert!(d.handles(AV_CODEC_ID_AVS2));
    assert_eq!(d.codec_ids[0], AV_CODEC_ID_AVS2);
    assert_eq!(d.codec_ids[1], 0); // AV_CODEC_ID_NONE padding
    let p = Avs2Parser::new();
    assert_eq!(p.codec_id(), AV_CODEC_ID_AVS2);
}

#[test]
fn chunked_equivalence_all_fixtures() {
    for c in CAPTURED {
        let data = fixture(c.name);
        let whole = parse_all(&data, c.len.max(1));
        for chunk in 1..=64usize {
            let got = parse_all(&data, chunk);
            assert_eq!(
                got.iter().map(|p| &p.data).collect::<Vec<_>>(),
                whole.iter().map(|p| &p.data).collect::<Vec<_>>(),
                "{} chunk {chunk}",
                c.name
            );
            assert_eq!(
                got.iter().map(|p| p.key_frame).collect::<Vec<_>>(),
                whole.iter().map(|p| p.key_frame).collect::<Vec<_>>(),
                "{} chunk {chunk} key",
                c.name
            );
            assert_eq!(
                got.iter().map(|p| p.pict_type).collect::<Vec<_>>(),
                whole.iter().map(|p| p.pict_type).collect::<Vec<_>>(),
                "{} chunk {chunk} pict",
                c.name
            );
        }
    }
}

/// Build a sequence-header unit (payload padded to a 16-byte reader window).
fn seq_unit(profile: u32, width: u32, height: u32, sample_precision: u32, fr_code: u32, low_delay: u32) -> Vec<u8> {
    let mut bits: Vec<u8> = Vec::new();
    let mut put = |val: u32, n: u32| {
        for i in (0..n).rev() {
            bits.push(((val >> i) & 1) as u8);
        }
    };
    put(profile, 8);
    put(0x14, 8); // level
    put(1, 1); // progressive
    put(0, 1); // field
    put(width, 14);
    put(height, 14);
    put(1, 2); // chroma
    put(sample_precision, 3);
    if profile == 0x22 {
        put(2, 3); // encoding_precision
    }
    put(1, 4); // aspect
    put(fr_code, 4);
    put(0, 18);
    put(1, 1);
    put(0, 12);
    put(low_delay, 1);
    while bits.len() < 16 * 8 {
        bits.push(0);
    }
    let mut out = vec![0u8, 0, 1, 0xB0];
    for ch in bits.chunks(8) {
        let mut b = 0u8;
        for &bit in ch {
            b = (b << 1) | bit;
        }
        out.push(b);
    }
    out
}

fn pic_unit(code: u8, pic_code_type: Option<u8>, payload_len: usize) -> Vec<u8> {
    let mut v = vec![0u8, 0, 1, code];
    v.resize(4 + payload_len, 0x5A);
    if let Some(t) = pic_code_type {
        if payload_len > 4 {
            v[8] = (v[8] & !0x3) | (t & 0x3);
        }
    }
    v
}

#[test]
fn pict_type_matrix() {
    // B6 with buf[8] & 3: 1 -> P, 3 -> S, 0/2 -> B; short units keep the
    // previous pict_type. The parser's first loop skips B0, so a leading
    // sequence header is always bundled with the first picture; a direct
    // B3 + B6 chain observes every code type.
    let mut data = pic_unit(0xB3, None, 8);
    for t in 0..4u8 {
        data.extend_from_slice(&pic_unit(0xB6, Some(t), 8));
    }
    data.extend_from_slice(&pic_unit(0xB6, None, 3)); // 7 bytes
    data.extend_from_slice(&pic_unit(0xB6, None, 5)); // 9 bytes
    let got = parse_all(&data, data.len());
    assert_eq!(got.len(), 7, "packets: {got:?}");
    assert_eq!(got[0].pict_type, PT_I); // I pic
    assert_eq!(got[1].pict_type, PT_B); // t=0
    assert_eq!(got[2].pict_type, PT_P); // t=1
    assert_eq!(got[3].pict_type, PT_B); // t=2
    assert_eq!(got[4].pict_type, PT_S); // t=3
    assert_eq!(got[5].pict_type, PT_S); // 7 bytes: unchanged
    assert_eq!(got[6].pict_type, PT_S); // 9 bytes: unchanged
    assert_eq!(got[0].key_frame, 1);
    for p in &got[1..] {
        assert_eq!(p.key_frame, 0);
    }
}

#[test]
fn seq_header_bundled_with_first_picture() {
    // The parser's first loop skips B0, so a leading sequence header is
    // bundled with the first picture; its fields are parsed from the head.
    let mut data = seq_unit(0x20, 64, 48, 1, 3, 0);
    data.extend_from_slice(&pic_unit(0xB3, None, 8));
    let got = parse_all(&data, data.len());
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].width, 64);
    assert_eq!(got[0].height, 48);
    assert_eq!(got[0].key_frame, 1);
    assert_eq!(got[0].pict_type, PT_I);
}

#[test]
fn seq_header_own_packet_at_eof() {
    // I picture, then a sequence header followed only by user data: the
    // header is its own frame (EOF flush) and is parsed.
    let mut data = pic_unit(0xB3, None, 8);
    data.extend_from_slice(&seq_unit(0x20, 320, 240, 1, 3, 0));
    data.extend_from_slice(&[0, 0, 1, 0xB2, b'h', b'i']);
    let got = parse_all(&data, data.len());
    assert_eq!(got.len(), 2, "packets: {got:?}");
    assert_eq!(got[0].pict_type, PT_I);
    assert_eq!(got[0].width, 0); // not parsed yet
    assert_eq!(got[1].width, 320);
    assert_eq!(got[1].height, 240);
    assert_eq!(got[1].framerate, AVRational::new(25, 1));
    assert_eq!(got[1].key_frame, 1);
}

#[test]
fn main10_profile_shift() {
    // profile 0x22 inserts encoding_precision u(3) after sample_precision.
    let data = seq_unit(0x22, 1920, 1080, 2, 3, 0);
    let got = parse_all(&data, data.len());
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].width, 1920);
    assert_eq!(got[0].height, 1080);
    assert_eq!(got[0].framerate, AVRational::new(25, 1));
    assert_eq!(got[0].has_b_frames, 1);
}

#[test]
fn framerate_table_all_codes() {
    let tab: [(i32, i32); 16] = [
        (0, 0), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1),
        (50, 1), (60000, 1001), (60, 1), (100, 1), (120, 1), (200, 1),
        (240, 1), (300, 1), (0, 0), (0, 0),
    ];
    for code in 0..16u32 {
        let data = seq_unit(0x20, 64, 48, 1, code, 0);
        let got = parse_all(&data, data.len());
        assert_eq!(
            got[0].framerate,
            AVRational::new(tab[code as usize].0, tab[code as usize].1),
            "code {code}"
        );
    }
}

#[test]
fn ffalign_and_low_delay() {
    let data = seq_unit(0x20, 16383, 16383, 1, 15, 0);
    let got = parse_all(&data, data.len());
    assert_eq!(got[0].width, 16383);
    assert_eq!(got[0].height, 16383);
    assert_eq!(got[0].coded_width, 16384);
    assert_eq!(got[0].coded_height, 16384);

    let ld = seq_unit(0x20, 1, 1, 1, 0, 1);
    let got = parse_all(&ld, ld.len());
    assert_eq!(got[0].has_b_frames, 0);
    assert_eq!(got[0].coded_width, 8);
    assert_eq!(got[0].coded_height, 8);
    assert_eq!(got[0].framerate, AVRational::new(0, 0));
}

#[test]
fn short_seq_header_eof_ignored() {
    // I picture followed by a truncated (3-byte) sequence header at EOF:
    // the second frame is 7 bytes, below the 15-byte reader window.
    let data = fixture("synth_short_seq_eof");
    let got = parse_all(&data, 1);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].key_frame, 1);
    assert_eq!(got[0].width, 0); // never parsed
    assert_eq!(got[1].key_frame, 1); // unchanged by the skipped header
    assert_eq!(got[1].width, 0);
}

#[test]
fn complete_frames_flag() {
    let mut reg = ParserRegistry::new();
    reg.register(Avs2Parser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_AVS2).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AVS2;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let data = [0u8, 0, 1, 0xB3, 1, 2, 3];
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    assert_eq!(index, data.len() as i32);
    assert_eq!(pkt.unwrap().data(), &data[..]);
    // No buffering: the same call again emits the same packet.
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 7).unwrap();
    assert_eq!(index, data.len() as i32);
    assert_eq!(pkt.unwrap().data(), &data[..]);
}

#[test]
fn overread_negative_index() {
    // The 00 00 01 prefix of the second unit straddles the chunk boundary:
    // the first packet ends before it, the second starts with it (the C
    // parser returns a negative index and re-feeds the same bytes).
    let mut data = seq_unit(0x20, 64, 48, 1, 3, 0);
    data.extend_from_slice(&pic_unit(0xB3, None, 6));
    data.extend_from_slice(&pic_unit(0xB6, Some(1), 6));
    let split = data.len() - 7; // tail starts at the P picture's B6 byte
    let chunks = [&data[..split], &data[split..]];
    let got = parse_chunks(&chunks);
    assert_eq!(got.len(), 2, "packets: {got:?}");
    assert_eq!(got[0].data, data[..split - 3]); // seq + I pic
    assert_eq!(got[1].data, data[split - 3..]); // 00 00 01 + P pic
    assert_eq!(got[0].key_frame, 1);
    assert_eq!(got[1].key_frame, 0);
    assert_eq!(got[1].pict_type, PT_P);
}

#[test]
fn truncation_never_panics() {
    // Every truncation must decode (or fail) without panicking. Short
    // prefixes are probed byte-by-byte (start-code splits); longer ones use
    // a coarse step. Chunk=1 over full fixtures is covered by
    // chunked_equivalence_all_fixtures.
    for c in CAPTURED {
        let data = fixture(c.name);
        let mut lens: Vec<usize> = (0..=64.min(data.len())).collect();
        lens.extend((65..data.len()).step_by(251));
        lens.push(data.len());
        lens.sort_unstable();
        lens.dedup();
        for len in lens {
            let _ = parse_all(&data[..len], 7);
            if len <= 128 {
                let _ = parse_all(&data[..len], 1);
            }
        }
    }
}

#[test]
fn empty_and_garbage_flush() {
    // C ff_combine_frame flushes any buffered tail at EOF, so a stream with
    // no start code still yields one final packet.
    assert!(parse_all(&[], 1).is_empty());
    let zeros = parse_all(&[0u8; 7], 1);
    assert_eq!(zeros.len(), 1);
    assert_eq!(zeros[0].data, vec![0u8; 7]);
    assert_eq!(zeros[0].key_frame, -1); // no start code: untouched
    let garbage = parse_all(b"no start codes here", 2);
    assert_eq!(garbage.len(), 1);
    assert_eq!(garbage[0].data, b"no start codes here".to_vec());
}
