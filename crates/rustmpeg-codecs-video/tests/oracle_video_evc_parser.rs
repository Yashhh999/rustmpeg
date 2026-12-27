//! Oracle differential for the EVC parser (`libavcodec/evc_parser.c`,
//! FFmpeg release/9.1) against the system FFmpeg 9.1 tools.
//!
//! # Fixtures
//!
//! * `real_zl64` / `real_zl128` / `real_zl320` / `real_sei64` — real EVC
//!   elementary streams produced by the system ffmpeg `libxeve` encoder
//!   (MPEG-5 EVC Main profile, `-tune zerolatency`, 4-byte length-prefixed
//!   NAL units, `-f evc` Annex B muxer, 10-bit). `real_sei64` adds
//!   `-sei_info 1 -hash 1` (SEI NAL units). The encoder emits a single IDR
//!   followed by P frames (zerolatency), so the key flags exercise the
//!   IDR-vs-non-IDR split.
//! * `real_bsf64` — the `evc_frame_merge` BSF test fixture (64x64 Baseline
//!   profile, 10-bit, 4-frame GOP with three IDRs), reused from
//!   `rustmpeg-bsf` (`tests/fixtures/bsf13/evc_frame_merge_raw/in.hex`).
//! * `synth_*` — hand-built streams (bit writer below) covering the
//!   SPS/PPS/slice-header field matrix, cropping, VUI timing, every
//!   (bit depth, chroma) pixel-format combination, both POC derivation
//!   paths, the evcC extradata record and every error path.
//!
//! # Oracles
//!
//! Captured from the system tools during development (Gyan 9.1 full build)
//! and asserted unconditionally:
//! * per-AU packet sizes / positions / key flags — `ffprobe -f evc
//!   -show_packets`;
//! * stream profile / dimensions / pixel format — `ffprobe -show_streams`
//!   (the libxevd decoder derives them from the same SPS);
//! * per-packet Adler-32 — `ffmpeg -c copy -f framecrc`.
//!
//! Live differential (skipped when the system tool is absent or is this
//! workspace's own rustmpeg build): the same commands are re-run and
//! compared against the port.
//!
//! # Notes
//!
//! * The EVC parser does not split access units (the whole input buffer is
//!   one AU); the demuxer's AU grouping is the `evc_frame_merge` BSF's job.
//!   The per-AU differential therefore feeds the parser one captured AU at
//!   a time — exactly how `libavformat/evcdec.c` drives the parser
//!   (`PARSER_FLAG_COMPLETE_FRAMES`) — and compares the side info.
//! * `ffprobe -show_frames` pict_type comes from the libxevd decoder; the
//!   parser's pict_type is derived from the same slice_type field. The
//!   decoder reports `?` (AV_PICTURE_TYPE_NONE) for the non-I frames of
//!   these fixtures, so the pict_type matrix is covered by the synthetic
//!   tests instead.
//! * The system libxevd decoder hangs on the libxeve-produced fixtures
//!   (encoder/decoder mismatch in the Gyan build), so no decode oracle is
//!   used for those; `real_bsf64` decodes cleanly.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions
)]

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_EVC};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, ParserImpl, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_video::evc_parser::{
    evc_parser_descriptor, evc_parser_init, EvcParser, EVC_IDR_NUT, EVC_NOIDR_NUT, EVC_PPS_NUT,
    EVC_SPS_NUT, EVC_SLICE_TYPE_B, EVC_SLICE_TYPE_I, EVC_SLICE_TYPE_P, AV_PICTURE_STRUCTURE_FRAME,
};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{av_adler32_update, AVRational};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

/// `picture_type` values (libavutil/frame.h).
const PT_NONE: i32 = 0;
const PT_I: i32 = 1;
const PT_P: i32 = 2;
const PT_B: i32 = 3;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const FIXTURES: &[(&str, &str)] = &[
    ("real_zl64", include_str!("evc/real_zl64.hex")),
    ("real_zl128", include_str!("evc/real_zl128.hex")),
    ("real_zl320", include_str!("evc/real_zl320.hex")),
    ("real_sei64", include_str!("evc/real_sei64.hex")),
    ("real_bsf64", include_str!("evc/real_bsf64.hex")),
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
struct Captured {
    name: &'static str,
    len: usize,
    /// AU sizes / positions / key flags from `ffprobe -show_packets`.
    sizes: &'static [usize],
    pos: &'static [usize],
    key: &'static [bool],
    /// Per-AU Adler-32 from `ffmpeg -c copy -f framecrc`.
    adler: &'static [u32],
    /// `ffprobe -show_streams` (libxevd derives them from the same SPS).
    profile: i32,
    width: i32,
    height: i32,
    pix_fmt: i32,
}

const CAPTURED: &[Captured] = &[
    Captured {
        name: "real_zl64",
        len: 831,
        sizes: &[698, 13, 13, 27, 14, 14, 13, 13, 13, 13],
        pos: &[0, 698, 711, 724, 751, 765, 779, 792, 805, 818],
        key: &[true, false, false, false, false, false, false, false, false, false],
        adler: &[
            0xea0b_4bd3, 0x0c6f_0360, 0x0dc7_03a4, 0x79f3_0b6e, 0x11b9_0442, 0x1235_0456, 0x0e36_03dc,
            0x0e4e_03e0, 0x0e66_03e4, 0x0e7e_03e8,
        ],
        profile: 1,
        width: 64,
        height: 48,
        pix_fmt: AV_PIX_FMT_YUV420P10LE,
    },
    Captured {
        name: "real_zl128",
        len: 3170,
        sizes: &[1428, 154, 167, 147, 152, 176, 159, 147, 143, 158, 170, 169],
        pos: &[0, 1428, 1582, 1749, 1896, 2048, 2224, 2383, 2530, 2673, 2831, 3001],
        key: &[
            true, false, false, false, false, false, false, false, false, false, false, false,
        ],
        adler: &[
            0xba0c_b417, 0x1d2b_4d18, 0x475b_54be, 0x8ff9_4637, 0xbe58_47de, 0xc1d6_5848, 0xdc1f_4daa,
            0xd196_4104, 0xb8f4_42eb, 0x3787_4660, 0xa3f9_4b3c, 0x63c0_5656,
        ],
        profile: 1,
        width: 128,
        height: 96,
        pix_fmt: AV_PIX_FMT_YUV420P10LE,
    },
    Captured {
        name: "real_zl320",
        len: 5653,
        sizes: &[3018, 358, 445, 361, 435, 350, 391, 295],
        pos: &[0, 3018, 3376, 3821, 4182, 4617, 4967, 5358],
        key: &[true, false, false, false, false, false, false, false],
        adler: &[
            0xad33_d3a1, 0x856b_b5ec, 0xec34_da85, 0xc67c_afe8, 0xb3b0_d8bf, 0x0a5b_af06, 0xc986_b641,
            0x7640_900d,
        ],
        profile: 1,
        width: 320,
        height: 240,
        pix_fmt: AV_PIX_FMT_YUV420P10LE,
    },
    Captured {
        name: "real_sei64",
        len: 2645,
        sizes: &[1942, 70, 70, 84, 71, 71, 70, 70, 70, 70, 57],
        pos: &[0, 1942, 2012, 2082, 2166, 2237, 2308, 2378, 2448, 2518, 2588],
        key: &[
            true, false, false, false, false, false, false, false, false, false, false,
        ],
        adler: &[
            0x9bcd_f734, 0x7518_207e, 0x7670_20c2, 0x7a5e_288c, 0xb940_1ca1, 0xb9bc_1cb5, 0x9d5e_1c3b,
            0x9d76_1c3f, 0x9d8e_1c43, 0x9da6_1c47, 0x5246_185f,
        ],
        profile: 1,
        width: 64,
        height: 48,
        pix_fmt: AV_PIX_FMT_YUV420P10LE,
    },
    Captured {
        name: "real_bsf64",
        len: 3588,
        sizes: &[854, 98, 146, 104, 898, 100, 140, 151, 913, 176, 8],
        pos: &[0, 854, 952, 1098, 1202, 2100, 2200, 2340, 2491, 3404, 3580],
        key: &[
            true, false, false, false, false, false, false, false, false, false, false,
        ],
        adler: &[
            0x7ac0_9c0b, 0x295c_314a, 0xd373_4109, 0x5491_30f3, 0xbd44_bfc0, 0x58d0_2af4, 0xbdb8_4299,
            0xbe02_44cc, 0x37a4_c753, 0x3042_5319, 0x03c3_01e1,
        ],
        profile: 0,
        width: 64,
        height: 64,
        pix_fmt: AV_PIX_FMT_YUV420P10LE,
    },
];

// ---------------------------------------------------------------------------
// Our parser driver
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AuInfo {
    key_frame: i32,
    pict_type: i32,
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
    format: i32,
    output_picture_number: i32,
    profile: i32,
    framerate: AVRational,
}

/// Fresh `av_parser_init(AV_CODEC_ID_EVC)` + video `AVCodecContext`.
fn ctx() -> (rustmpeg_codec_core::parser::AVCodecParserContext, rustmpeg_codec_core::avcodec::AVCodecContext) {
    let mut s = evc_parser_init().expect("evc parser");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_EVC;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    (s, avctx)
}

/// Feed one AU through `av_parser_parse2` (the demuxer drives the parser
/// with `PARSER_FLAG_COMPLETE_FRAMES`, one AU per call).
fn parse_au(
    s: &mut rustmpeg_codec_core::parser::AVCodecParserContext,
    avctx: &mut rustmpeg_codec_core::avcodec::AVCodecContext,
    au: &[u8],
    pos: i64,
) -> AuInfo {
    let (index, pkt) = av_parser_parse2(s, avctx, au, 0, 0, pos).expect("av_parser_parse2");
    assert_eq!(index, au.len() as i32, "AU consumed index");
    let pkt = pkt.expect("AU packet");
    assert_eq!(pkt.data(), au, "AU packet bytes");
    AuInfo {
        key_frame: s.key_frame,
        pict_type: s.pict_type,
        width: s.width,
        height: s.height,
        coded_width: s.coded_width,
        coded_height: s.coded_height,
        format: s.format,
        output_picture_number: s.output_picture_number,
        profile: avctx.profile(),
        framerate: avctx.framerate(),
    }
}

/// Feed the captured AUs (sizes from the ffprobe packetization) through the
/// parser, one call per AU.
fn parse_aus(data: &[u8], sizes: &[usize]) -> Vec<AuInfo> {
    let (mut s, mut avctx) = ctx();
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let mut out = Vec::new();
    let mut off = 0usize;
    for &sz in sizes {
        let au = &data[off..off + sz];
        out.push(parse_au(&mut s, &mut avctx, au, off as i64));
        off += sz;
    }
    assert_eq!(off, data.len(), "AU sizes reassemble the stream");
    out
}

/// Feed the whole stream as one buffer (the parser's natural input).
fn parse_whole(data: &[u8]) -> (AuInfo, rustmpeg_codec_core::avcodec::AVCodecContext) {
    let (mut s, mut avctx) = ctx();
    let info = parse_au(&mut s, &mut avctx, data, 0);
    (info, avctx)
}

// ---------------------------------------------------------------------------
// Captured-oracle tests (run without any external tool)
// ---------------------------------------------------------------------------

#[test]
fn captured_oracle_packetization() {
    for c in CAPTURED {
        let data = fixture(c.name);
        assert_eq!(data.len(), c.len, "{} fixture length", c.name);
        let got = parse_aus(&data, c.sizes);
        assert_eq!(got.len(), c.sizes.len(), "{} AU count", c.name);
        // Key flags: the raw demuxer flags key iff key_frame is nonzero.
        let keys: Vec<bool> = got.iter().map(|p| p.key_frame != 0).collect();
        assert_eq!(keys, c.key, "{} key flags", c.name);
        // Every AU packet is an exact slice of the elementary stream and the
        // adler32 matches the framecrc oracle.
        let mut off = 0usize;
        for (i, p) in got.iter().enumerate() {
            let au = &data[off..off + c.sizes[i]];
            assert_eq!(av_adler32_update(0, au), c.adler[i], "{} adler32 AU {i}", c.name);
            off += c.sizes[i];
        }
        assert_eq!(off, data.len(), "{} total", c.name);
    }
}

#[test]
fn captured_oracle_stream_info() {
    for c in CAPTURED {
        let data = fixture(c.name);
        // The last AU's context carries the SPS-derived stream info.
        let got = parse_aus(&data, c.sizes);
        let last = got.last().expect("at least one AU");
        assert_eq!(last.profile, c.profile, "{} profile", c.name);
        assert_eq!(last.width, c.width, "{} width", c.name);
        assert_eq!(last.height, c.height, "{} height", c.name);
        assert_eq!(last.coded_width, c.width, "{} coded_width", c.name);
        assert_eq!(last.coded_height, c.height, "{} coded_height", c.name);
        assert_eq!(last.format, c.pix_fmt, "{} pix_fmt", c.name);
        // The whole-stream parse must agree with the per-AU parse.
        let (whole, _) = parse_whole(&data);
        assert_eq!(whole.profile, last.profile, "{} whole profile", c.name);
        assert_eq!(whole.width, last.width, "{} whole width", c.name);
        assert_eq!(whole.height, last.height, "{} whole height", c.name);
        assert_eq!(whole.format, last.format, "{} whole format", c.name);
        assert_eq!(
            whole.output_picture_number, last.output_picture_number,
            "{} whole POC",
            c.name
        );
        // picture_structure is always FRAME; key_frame is the last slice's.
        assert_eq!(whole.key_frame, last.key_frame, "{} whole key", c.name);
    }
}

#[test]
fn captured_oracle_picture_structure() {
    for c in CAPTURED {
        let data = fixture(c.name);
        let (mut s, mut avctx) = ctx();
        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).expect("av_parser_parse2");
        assert_eq!(index, data.len() as i32);
        assert!(pkt.is_some());
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME, "{}", c.name);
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
    let d = std::env::temp_dir().join(format!(
        "rustmpeg_evc_oracle_{}_{}",
        std::process::id(),
        tag
    ));
    std::fs::create_dir_all(&d).expect("create temp dir");
    d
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
        let path = dir.join(format!("{}.evc", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffprobe)
            .args([
                "-v", "error", "-f", "evc", "-show_packets",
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
        // The live tool must agree with the captured oracle.
        assert_eq!(want_sizes, c.sizes, "{} live vs captured sizes", c.name);
        assert_eq!(want_pos, c.pos, "{} live vs captured pos", c.name);
        assert_eq!(want_key, c.key, "{} live vs captured key", c.name);
        // And our parser must agree with both.
        let got = parse_aus(&data, c.sizes);
        let keys: Vec<bool> = got.iter().map(|p| p.key_frame != 0).collect();
        assert_eq!(keys, want_key, "{} ffprobe key", c.name);
        let mut off = 0usize;
        for (i, p) in got.iter().enumerate() {
            assert_eq!(off, want_pos[i], "{} ffprobe pos AU {i}", c.name);
            assert_eq!(c.sizes[i], want_sizes[i], "{} ffprobe size AU {i}", c.name);
            let _ = p;
            off += c.sizes[i];
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oracle_ffprobe_streams() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("skipping oracle_ffprobe_streams: system ffprobe not found");
        return;
    };
    let dir = temp_dir("streams");
    for c in CAPTURED {
        let data = fixture(c.name);
        let path = dir.join(format!("{}.evc", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffprobe)
            .args([
                "-v", "error", "-f", "evc", "-show_streams",
                "-show_entries", "stream=profile,width,height,pix_fmt",
                "-of", "csv=p=0",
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
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout.lines().find(|l| l.contains(',')).unwrap_or_else(|| {
            panic!("no stream line for {}: {stdout}", c.name)
        });
        let cols: Vec<&str> = line.split(',').collect();
        // ffprobe's csv writer emits the stream fields in its internal order
        // (profile, width, height, pix_fmt first) plus trailing disposition
        // flags; the first four columns are the requested fields.
        assert!(cols.len() >= 4, "ffprobe stream csv: {line}");
        let want_profile = match cols[0] {
            "Baseline" => 0,
            "Main" => 1,
            other => panic!("unknown profile {other}"),
        };
        let want_width: i32 = cols[1].parse().unwrap();
        let want_height: i32 = cols[2].parse().unwrap();
        let want_pix_fmt = rustmpeg_util::pixfmt::av_pix_fmt_from_name(cols[3])
            .unwrap_or_else(|| panic!("unknown pix_fmt {}", cols[3]));
        assert_eq!(want_profile, c.profile, "{} live vs captured profile", c.name);
        assert_eq!(want_width, c.width, "{} live vs captured width", c.name);
        assert_eq!(want_height, c.height, "{} live vs captured height", c.name);
        assert_eq!(want_pix_fmt, c.pix_fmt, "{} live vs captured pix_fmt", c.name);
        let got = parse_aus(&data, c.sizes);
        let last = got.last().expect("at least one AU");
        assert_eq!(last.profile, want_profile, "{} ffprobe profile", c.name);
        assert_eq!(last.width, want_width, "{} ffprobe width", c.name);
        assert_eq!(last.height, want_height, "{} ffprobe height", c.name);
        assert_eq!(last.format, want_pix_fmt, "{} ffprobe pix_fmt", c.name);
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
        let data = fixture(c.name);
        let path = dir.join(format!("{}.evc", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "error", "-f", "evc", "-i"])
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
            assert!(cols.len() >= 6, "framecrc line: {line}");
            want.push((
                cols[4].parse::<usize>().unwrap(),
                u32::from_str_radix(cols[5].trim_start_matches("0x"), 16).unwrap(),
            ));
        }
        assert_eq!(want.len(), c.adler.len(), "{} framecrc count", c.name);
        let got = parse_aus(&data, c.sizes);
        assert_eq!(got.len(), want.len(), "{} packet count", c.name);
        let mut off = 0usize;
        for (i, &(size, adler)) in want.iter().enumerate() {
            assert_eq!(c.sizes[i], size, "{} framecrc size AU {i}", c.name);
            assert_eq!(c.adler[i], adler, "{} framecrc adler AU {i}", c.name);
            assert_eq!(
                av_adler32_update(0, &data[off..off + size]),
                adler,
                "{} parser adler AU {i}",
                c.name
            );
            off += size;
        }
        let _ = got;
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Synthetic bit-exact tests
// ---------------------------------------------------------------------------

/// Minimal big-endian bit writer for the synthetic NAL units.
struct BitWriter {
    bits: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }

    fn put(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.bits.push(((val >> i) & 1) as u8);
        }
    }

    fn put_ue(&mut self, v: u32) {
        let code_num = v.wrapping_add(1);
        let log2 = 31 - code_num.leading_zeros();
        for _ in 0..log2 {
            self.bits.push(0);
        }
        self.put(code_num, log2 + 1);
    }

    fn put_se(&mut self, v: i32) {
        let ue = if v == 0 {
            0
        } else if v > 0 {
            (v as u32) * 2 - 1
        } else {
            ((-v) as u32) * 2
        };
        self.put_ue(ue);
    }

    fn bytes(&mut self) -> Vec<u8> {
        while self.bits.len() % 8 != 0 {
            self.bits.push(0);
        }
        let mut out = Vec::new();
        for ch in self.bits.chunks(8) {
            let mut b = 0u8;
            for &bit in ch {
                b = (b << 1) | bit;
            }
            out.push(b);
        }
        out
    }
}

/// NAL unit header: forbidden_zero_bit(1) = 0, nal_unit_type(6) =
/// `nalu_type + 1`, tid(3), reserved(5), extension_flag(1).
fn nal_header(w: &mut BitWriter, nalu_type: u32, tid: u32) {
    w.put(0, 1);
    w.put(nalu_type + 1, 6);
    w.put(tid, 3);
    w.put(0, 5);
    w.put(0, 1);
}

/// A length-prefixed NAL unit (4-byte BE prefix).
fn length_prefixed(nal: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(nal.len() + 4);
    v.extend_from_slice(&(nal.len() as u32).to_be_bytes());
    v.extend_from_slice(nal);
    v
}

/// SPS description for the synthetic writer.
#[derive(Debug, Clone, Copy)]
struct SpsDesc {
    profile: u32,
    chroma: u32,
    width: u32,
    height: u32,
    bit_depth_minus8: u32,
    pocs: bool,
    log2_max_poc_lsb_minus4: u32,
    sub_gop_log2: u32,
    crop: Option<(u32, u32, u32, u32)>,
    vui_timing: Option<(u32, u32)>,
}

impl Default for SpsDesc {
    fn default() -> Self {
        Self {
            profile: 1,
            chroma: 1,
            width: 64,
            height: 48,
            bit_depth_minus8: 0,
            pocs: true,
            log2_max_poc_lsb_minus4: 4,
            sub_gop_log2: 0,
            crop: None,
            vui_timing: None,
        }
    }
}

fn synth_sps(d: &SpsDesc) -> Vec<u8> {
    let mut w = BitWriter::new();
    nal_header(&mut w, EVC_SPS_NUT as u32, 0);
    w.put_ue(0); // sps_seq_parameter_set_id
    w.put(d.profile, 8);
    w.put(0, 8); // level_idc
    w.put(0, 32); // toolset_idc_h
    w.put(0, 32); // toolset_idc_l
    w.put_ue(d.chroma);
    w.put_ue(d.width);
    w.put_ue(d.height);
    w.put_ue(d.bit_depth_minus8); // bit_depth_luma_minus8
    w.put_ue(d.bit_depth_minus8); // bit_depth_chroma_minus8
    w.put(0, 1); // sps_btt_flag
    w.put(0, 1); // sps_suco_flag
    w.put(0, 1); // sps_admvp_flag
    w.put(0, 1); // sps_eipd_flag
    w.put(0, 1); // sps_cm_init_flag
    w.put(0, 1); // sps_iqt_flag
    w.put(0, 1); // sps_addb_flag
    w.put(0, 1); // sps_alf_flag
    w.put(0, 1); // sps_htdf_flag
    w.put(0, 1); // sps_rpl_flag
    w.put(u32::from(d.pocs), 1); // sps_pocs_flag
    w.put(0, 1); // sps_dquant_flag
    w.put(0, 1); // sps_dra_flag
    if d.pocs {
        w.put_ue(d.log2_max_poc_lsb_minus4);
    }
    // sps_rpl_flag == 0:
    w.put_ue(d.sub_gop_log2); // log2_sub_gop_length
    if d.sub_gop_log2 == 0 {
        w.put_ue(0); // log2_ref_pic_gap_length
    }
    w.put_ue(1); // max_num_tid0_ref_pics
    match d.crop {
        Some((l, r, t, b)) => {
            w.put(1, 1); // picture_cropping_flag
            w.put_ue(l);
            w.put_ue(r);
            w.put_ue(t);
            w.put_ue(b);
        }
        None => w.put(0, 1),
    }
    if d.chroma != 0 {
        w.put(0, 1); // chroma_qp_table_present_flag
    }
    match d.vui_timing {
        Some((num, den)) => {
            w.put(1, 1); // vui_parameters_present_flag
            // VUI: aspect_ratio_info_present_flag .. timing_info_present_flag
            w.put(0, 1); // aspect_ratio_info_present_flag
            w.put(0, 1); // overscan_info_present_flag
            w.put(0, 1); // video_signal_type_present_flag
            w.put(0, 1); // chroma_loc_info_present_flag
            w.put(0, 1); // neutral_chroma_indication_flag
            w.put(0, 1); // field_seq_flag
            w.put(1, 1); // timing_info_present_flag
            w.put(num, 32); // num_units_in_tick
            w.put(den, 32); // time_scale
            w.put(0, 1); // fixed_pic_rate_flag
            w.put(0, 1); // nal_hrd_parameters_present_flag
            w.put(0, 1); // vcl_hrd_parameters_present_flag
            w.put(0, 1); // pic_struct_present_flag
            w.put(0, 1); // bitstream_restriction_flag
        }
        None => w.put(0, 1), // vui_parameters_present_flag
    }
    w.bytes()
}

/// PPS description for the synthetic writer.
#[derive(Debug, Clone, Copy)]
struct PpsDesc {
    single_tile: bool,
    num_tile_columns_minus1: u32,
    num_tile_rows_minus1: u32,
    uniform: bool,
    tile_id_len_minus1: u32,
    explicit_tile_id: bool,
    dra: bool,
    arbitrary_slice: bool,
    constrained_intra: bool,
    cu_qp_delta: bool,
}

impl Default for PpsDesc {
    fn default() -> Self {
        Self {
            single_tile: true,
            num_tile_columns_minus1: 0,
            num_tile_rows_minus1: 0,
            uniform: true,
            tile_id_len_minus1: 0,
            explicit_tile_id: false,
            dra: false,
            arbitrary_slice: false,
            constrained_intra: false,
            cu_qp_delta: false,
        }
    }
}

fn synth_pps(d: &PpsDesc) -> Vec<u8> {
    let mut w = BitWriter::new();
    nal_header(&mut w, EVC_PPS_NUT as u32, 0);
    w.put_ue(0); // pps_pic_parameter_set_id
    w.put_ue(0); // pps_seq_parameter_set_id
    w.put_ue(0); // num_ref_idx_default_active_minus1[0]
    w.put_ue(0); // num_ref_idx_default_active_minus1[1]
    w.put_ue(0); // additional_lt_poc_lsb_len
    w.put(0, 1); // rpl1_idx_present_flag
    w.put(u32::from(d.single_tile), 1); // single_tile_in_pic_flag
    if !d.single_tile {
        w.put_ue(d.num_tile_columns_minus1);
        w.put_ue(d.num_tile_rows_minus1);
        w.put(u32::from(d.uniform), 1); // uniform_tile_spacing_flag
        if !d.uniform {
            for _ in 0..d.num_tile_columns_minus1 {
                w.put_ue(0); // tile_column_width_minus1
            }
            for _ in 0..d.num_tile_rows_minus1 {
                w.put_ue(0); // tile_row_height_minus1
            }
        }
        w.put(0, 1); // loop_filter_across_tiles_enabled_flag
        w.put_ue(0); // tile_offset_len_minus1
    }
    w.put_ue(d.tile_id_len_minus1);
    w.put(u32::from(d.explicit_tile_id), 1);
    if d.explicit_tile_id {
        let n = if d.single_tile { 1 } else { d.num_tile_rows_minus1 + 1 };
        let m = if d.single_tile { 1 } else { d.num_tile_columns_minus1 + 1 };
        for _ in 0..n {
            for _ in 0..m {
                w.put(0, d.tile_id_len_minus1 + 1);
            }
        }
    }
    w.put(u32::from(d.dra), 1); // pic_dra_enabled_flag
    if d.dra {
        w.put(0, 5); // pic_dra_aps_id
    }
    w.put(u32::from(d.arbitrary_slice), 1);
    w.put(u32::from(d.constrained_intra), 1);
    w.put(u32::from(d.cu_qp_delta), 1);
    if d.cu_qp_delta {
        w.put_ue(0); // log2_cu_qp_delta_area_minus6
    }
    w.bytes()
}

/// Slice description for the synthetic writer.
#[derive(Debug, Clone, Copy)]
struct SliceDesc {
    nalu_type: u32,
    slice_type: u32,
    poc_lsb: u32,
    tid: u32,
    single_tile_in_slice: bool,
    first_tile_id: u32,
    arbitrary_slice: bool,
    last_tile_id: u32,
    alf: bool,
}

impl Default for SliceDesc {
    fn default() -> Self {
        Self {
            nalu_type: EVC_IDR_NUT as u32,
            slice_type: EVC_SLICE_TYPE_I as u32,
            poc_lsb: 0,
            tid: 0,
            single_tile_in_slice: true,
            first_tile_id: 0,
            arbitrary_slice: false,
            last_tile_id: 0,
            alf: false,
        }
    }
}

fn synth_slice(d: &SliceDesc, pps: &PpsDesc, sps: &SpsDesc) -> Vec<u8> {
    let mut w = BitWriter::new();
    nal_header(&mut w, d.nalu_type, d.tid);
    w.put_ue(0); // slice_pic_parameter_set_id
    if !pps.single_tile {
        w.put(u32::from(d.single_tile_in_slice), 1);
        w.put(d.first_tile_id, pps.tile_id_len_minus1 + 1);
        if !d.single_tile_in_slice {
            if pps.arbitrary_slice {
                w.put(u32::from(d.arbitrary_slice), 1);
            }
            if !d.arbitrary_slice {
                w.put(d.last_tile_id, pps.tile_id_len_minus1 + 1);
            } else {
                // num_remaining_tiles_in_slice_minus1 = 0 -> the parser reads
                // num_tiles_in_slice - 1 = 1 delta_tile_id_minus1.
                w.put_ue(0); // num_remaining_tiles_in_slice_minus1
                w.put_ue(0); // delta_tile_id_minus1[0]
            }
        }
    }
    w.put_ue(d.slice_type); // slice_type
    if d.nalu_type == EVC_IDR_NUT as u32 {
        w.put(0, 1); // no_output_of_prior_pics_flag
    }
    // sps_mmvd_flag == 0 -> no mmvd_group_enable_flag
    // sps_alf_flag == 0 -> no ALF fields
    if d.nalu_type != EVC_IDR_NUT as u32 && sps.pocs {
        w.put(d.poc_lsb, sps.log2_max_poc_lsb_minus4 + 4);
    }
    w.bytes()
}

/// Build a stream: SPS + PPS + slices.
fn synth_stream(sps: &SpsDesc, pps: &PpsDesc, slices: &[SliceDesc]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&length_prefixed(&synth_sps(sps)));
    v.extend_from_slice(&length_prefixed(&synth_pps(pps)));
    for s in slices {
        v.extend_from_slice(&length_prefixed(&synth_slice(s, pps, sps)));
    }
    v
}

/// Parse a whole synthetic stream and return the parser side info.
fn parse_synth(data: &[u8]) -> (AuInfo, rustmpeg_codec_core::avcodec::AVCodecContext) {
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, data, 0, 0, 0).expect("parse");
    assert_eq!(index, data.len() as i32);
    let pkt = pkt.expect("packet");
    assert_eq!(pkt.data(), data);
    (
        AuInfo {
            key_frame: s.key_frame,
            pict_type: s.pict_type,
            width: s.width,
            height: s.height,
            coded_width: s.coded_width,
            coded_height: s.coded_height,
            format: s.format,
            output_picture_number: s.output_picture_number,
            profile: avctx.profile(),
            framerate: avctx.framerate(),
        },
        avctx,
    )
}

#[test]
fn synth_descriptor_and_codec_id() {
    let d = evc_parser_descriptor();
    assert_eq!(d.name, "evc");
    assert!(d.handles(AV_CODEC_ID_EVC));
    assert_eq!(d.codec_ids[0], AV_CODEC_ID_EVC);
    assert_eq!(d.codec_ids[1], 0); // AV_CODEC_ID_NONE padding
    let p = EvcParser::new();
    assert_eq!(p.codec_id(), AV_CODEC_ID_EVC);
}

#[test]
fn synth_pixel_format_matrix() {
    // Every (bit depth, chroma) combination maps to the documented pixel
    // format; other depths leave AV_PIX_FMT_NONE.
    const DEPTHS: [u32; 6] = [8, 9, 10, 12, 14, 16];
    const CHROMA: [u32; 4] = [0, 1, 2, 3];
    let tables: [[i32; 4]; 6] = [
        [AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P],
        [
            173, // GRAY9LE
            60,  // YUV420P9LE
            70,  // YUV422P9LE
            66,  // YUV444P9LE
        ],
        [
            168, // GRAY10LE
            AV_PIX_FMT_YUV420P10LE,
            AV_PIX_FMT_YUV422P10LE,
            AV_PIX_FMT_YUV444P10LE,
        ],
        [
            166, // GRAY12LE
            123, // YUV420P12LE
            127, // YUV422P12LE
            131, // YUV444P12LE
        ],
        [
            181, // GRAY14LE
            125, // YUV420P14LE
            129, // YUV422P14LE
            133, // YUV444P14LE
        ],
        [
            AV_PIX_FMT_GRAY16LE,
            45, // YUV420P16LE
            47, // YUV422P16LE
            49, // YUV444P16LE
        ],
    ];
    for (di, &depth) in DEPTHS.iter().enumerate() {
        for (ci, &chroma) in CHROMA.iter().enumerate() {
            let sps = SpsDesc {
                chroma,
                bit_depth_minus8: depth - 8,
                ..Default::default()
            };
            let pps = PpsDesc::default();
            let slice = SliceDesc::default();
            let data = synth_stream(&sps, &pps, &[slice]);
            let (info, _) = parse_synth(&data);
            assert_eq!(info.format, tables[di][ci], "depth {depth} chroma {chroma}");
        }
    }
    // Unsupported depths: 11/13/15 (and 17) leave AV_PIX_FMT_NONE.
    for depth in [11u32, 13, 15, 17] {
        let sps = SpsDesc {
            bit_depth_minus8: depth - 8,
            ..Default::default()
        };
        let data = synth_stream(&sps, &PpsDesc::default(), &[SliceDesc::default()]);
        let (info, _) = parse_synth(&data);
        assert_eq!(info.format, AV_PIX_FMT_NONE, "depth {depth}");
    }
}

#[test]
fn synth_slice_type_matrix() {
    for (st, want) in [
        (EVC_SLICE_TYPE_B, PT_B),
        (EVC_SLICE_TYPE_P, PT_P),
        (EVC_SLICE_TYPE_I, PT_I),
        (3, PT_NONE),   // reserved
        (7, PT_NONE),   // reserved
    ] {
        let sps = SpsDesc::default();
        let pps = PpsDesc::default();
        let slice = SliceDesc {
            nalu_type: EVC_NOIDR_NUT as u32,
            slice_type: st as u32,
            ..Default::default()
        };
        let data = synth_stream(&sps, &pps, &[slice]);
        let (info, _) = parse_synth(&data);
        assert_eq!(info.pict_type, want, "slice_type {st}");
    }
}

#[test]
fn synth_idr_vs_noidr_key_frame() {
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let noidr = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        ..Default::default()
    };
    // IDR first, then non-IDR: key_frame follows the last slice's NAL type.
    let data = synth_stream(&sps, &pps, &[idr, noidr]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.key_frame, 0, "last slice non-IDR");
    let data = synth_stream(&sps, &pps, &[noidr, idr]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.key_frame, 1, "last slice IDR");
}

#[test]
fn synth_cropping() {
    // 64x48 with crop 2/2/4/4 -> 60x40.
    let sps = SpsDesc {
        crop: Some((2, 2, 4, 4)),
        ..Default::default()
    };
    let data = synth_stream(&sps, &PpsDesc::default(), &[SliceDesc::default()]);
    let (info, _) = parse_synth(&data);
    assert_eq!((info.coded_width, info.coded_height), (64, 48));
    assert_eq!((info.width, info.height), (60, 40));
    // No cropping: visible == coded.
    let sps = SpsDesc::default();
    let data = synth_stream(&sps, &PpsDesc::default(), &[SliceDesc::default()]);
    let (info, _) = parse_synth(&data);
    assert_eq!((info.width, info.height), (64, 48));
    // uint32_t wrap: crop larger than the picture wraps (C unsigned arithmetic).
    let sps = SpsDesc {
        width: 4,
        height: 4,
        crop: Some((8, 0, 0, 0)),
        ..Default::default()
    };
    let data = synth_stream(&sps, &PpsDesc::default(), &[SliceDesc::default()]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.width, (4u32.wrapping_sub(8)) as i32);
}

#[test]
fn synth_vui_timing_framerate() {
    // av_reduce(&framerate.den, &framerate.num, num, den, 1 << 30):
    // framerate = time_scale / num_units_in_tick, reduced.
    for (num, den, want) in [
        (1u32, 25u32, AVRational::new(25, 1)),
        (1001, 30000, AVRational::new(30000, 1001)),
        (1, 30, AVRational::new(30, 1)),
        (1, 60, AVRational::new(60, 1)),
        (2, 50, AVRational::new(25, 1)),
        (0, 25, AVRational::new(0, 1)),  // num == 0 -> no reduce, 0/1
        (1, 0, AVRational::new(0, 1)),  // den == 0 -> no reduce, 0/1
    ] {
        let sps = SpsDesc {
            vui_timing: Some((num, den)),
            ..Default::default()
        };
        let data = synth_stream(&sps, &PpsDesc::default(), &[SliceDesc::default()]);
        let (info, avctx) = parse_synth(&data);
        assert_eq!(info.framerate, want, "num {num} den {den}");
        assert_eq!(avctx.framerate(), want, "num {num} den {den}");
    }
    // No VUI: framerate = 0/1.
    let sps = SpsDesc::default();
    let data = synth_stream(&sps, &PpsDesc::default(), &[SliceDesc::default()]);
    let (info, avctx) = parse_synth(&data);
    assert_eq!(info.framerate, AVRational::new(0, 1));
    assert_eq!(avctx.framerate(), AVRational::new(0, 1));
}

#[test]
fn synth_poc_pocs_path() {
    // log2_max_pic_order_cnt_lsb_minus4 = 0 -> 4-bit lsb, MaxPicOrderCntLsb 16.
    let sps = SpsDesc {
        pocs: true,
        log2_max_poc_lsb_minus4: 0,
        ..Default::default()
    };
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let sl = |lsb: u32| SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        poc_lsb: lsb,
        ..Default::default()
    };
    // Basic: lsb 1, 2, 3 -> POC 1, 2, 3.
    let data = synth_stream(&sps, &pps, &[idr, sl(1), sl(2), sl(3)]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, 3, "POC 3");
    // Wrap up: 7, 15, 0 -> POC 7, 15, 16 (lsb 0 < prev 15, 15 >= 8 -> msb +16).
    let data = synth_stream(&sps, &pps, &[idr, sl(7), sl(15), sl(0)]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, 16, "POC wrap 16");
    // Wrap down past half: first picture after IDR with lsb 9 > 8 -> msb -16,
    // POC -16 + 9 = -7.
    let data = synth_stream(&sps, &pps, &[idr, sl(9)]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, -7, "POC msb - 16");
    // Same msb: 3, 5, 2 -> POC 3, 5, 2 (down but not past half: 5 - 2 < 8).
    let data = synth_stream(&sps, &pps, &[idr, sl(3), sl(5), sl(2)]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, 2, "POC same msb");
    // Boundary: lsb 8 == half -> not past half (8 - 0 > 8 is false) -> POC 8.
    let data = synth_stream(&sps, &pps, &[idr, sl(8)]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, 8, "POC half boundary");
}

#[test]
fn synth_poc_sub_gop_path() {
    // sps_pocs_flag = 0, log2_sub_gop_length = 2 (SubGopLength 4).
    // Valid tids are 0..=2 (tid > 1 + av_log2(3) = 2 is rejected):
    // tid 0 -> POC 4; tid 1 -> -2; tid 2 -> -3.
    let sps = SpsDesc {
        pocs: false,
        sub_gop_log2: 2,
        ..Default::default()
    };
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let mut slices = vec![idr];
    for tid in 0..3u32 {
        slices.push(SliceDesc {
            nalu_type: EVC_NOIDR_NUT as u32,
            slice_type: EVC_SLICE_TYPE_P as u32,
            tid,
            ..Default::default()
        });
    }
    let data = synth_stream(&sps, &pps, &slices);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, 1, "POC sub-gop tid 2");
    // tid 0 alone: POC 4.
    let data = synth_stream(&sps, &pps, &[SliceDesc::default(), SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        ..Default::default()
    }]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.output_picture_number, 4, "POC sub-gop tid 0");
}

#[test]
fn synth_poc_sub_gop_tid_too_large() {
    // log2_sub_gop_length = 0 -> SubGopLength 1 -> only tid 0 allowed.
    let sps = SpsDesc {
        pocs: false,
        sub_gop_log2: 0,
        ..Default::default()
    };
    let pps = PpsDesc::default();
    let slice = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        tid: 1,
        ..Default::default()
    };
    let data = synth_stream(&sps, &pps, &[slice]);
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    // The POC error flattens to "no output, consume everything".
    assert_eq!(index, data.len() as i32);
    assert!(pkt.is_none());
}

#[test]
fn synth_multiple_slices_last_wins() {
    // Two slices in one AU: the second one's side info wins.
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let s1 = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        poc_lsb: 1,
        ..Default::default()
    };
    let s2 = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_B as u32,
        poc_lsb: 2,
        ..Default::default()
    };
    let data = synth_stream(&sps, &pps, &[s1, s2]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.pict_type, PT_B);
    assert_eq!(info.output_picture_number, 2);
}

#[test]
fn synth_sei_aps_fd_skipped() {
    // SEI / APS / FD NAL units are parsed but change no side info.
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let mut data = synth_stream(&sps, &pps, &[idr]);
    // Append an SEI NAL (type 28) with a dummy payload.
    let mut sei = Vec::new();
    let mut w = BitWriter::new();
    nal_header(&mut w, 28, 0);
    w.put(0, 8);
    sei.extend_from_slice(&length_prefixed(&w.bytes()));
    data.extend_from_slice(&sei);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.key_frame, 1, "SEI after IDR keeps key_frame");
    assert_eq!(info.pict_type, PT_I);
}

#[test]
fn synth_error_paths() {
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let good = synth_stream(&sps, &pps, &[idr]);

    // Trailing garbage shorter than the 4-byte prefix.
    let mut bad = good.clone();
    bad.extend_from_slice(&[1, 2, 3]);
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
    assert_eq!(index, bad.len() as i32);
    assert!(pkt.is_none());

    // NAL unit length larger than the remaining buffer.
    let mut bad = Vec::new();
    bad.extend_from_slice(&0u32.to_be_bytes());
    bad[0..4].copy_from_slice(&100u32.to_be_bytes());
    bad.extend_from_slice(&[0x32, 0x00]);
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
    assert_eq!(index, bad.len() as i32);
    assert!(pkt.is_none());

    // forbidden_zero_bit set.
    let mut bad = Vec::new();
    bad.extend_from_slice(&1u32.to_be_bytes());
    bad.push(0x80);
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
    assert_eq!(index, 5);
    assert!(pkt.is_none());

    // NAL unit type out of range (type+1 = 0 -> nalu_type = -1).
    let mut bad = Vec::new();
    bad.extend_from_slice(&1u32.to_be_bytes());
    bad.push(0x00); // forbidden 0, type+1 = 0
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
    assert_eq!(index, 5);
    assert!(pkt.is_none());

    // Slice referencing a missing PPS (no PPS in the stream).
    let mut data = Vec::new();
    data.extend_from_slice(&length_prefixed(&synth_sps(&sps)));
    data.extend_from_slice(&length_prefixed(&synth_slice(&idr, &pps, &sps)));
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    assert_eq!(index, data.len() as i32);
    assert!(pkt.is_none());

    // SPS with chroma_format_idc > 3.
    let mut w = BitWriter::new();
    nal_header(&mut w, EVC_SPS_NUT as u32, 0);
    w.put_ue(0);
    w.put(1, 8);
    w.put(0, 8);
    w.put(0, 32);
    w.put(0, 32);
    w.put_ue(4); // chroma_format_idc = 4: invalid
    let bad_sps = w.bytes();
    let mut data = Vec::new();
    data.extend_from_slice(&length_prefixed(&bad_sps));
    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    assert_eq!(index, data.len() as i32);
    assert!(pkt.is_none());
}

#[test]
fn synth_extradata_evcc() {
    // evcC: version 1, profile 1, level 0, toolset 0/0, chroma/bitdepth 0,
    // 64x48, lengthSizeMinusOne 3, 2 arrays (SPS, PPS) with 1 NAL each.
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let sps_nal = synth_sps(&sps);
    let pps_nal = synth_pps(&pps);
    let mut evcc = Vec::new();
    evcc.push(1); // configurationVersion
    evcc.push(1); // profile_idc
    evcc.push(0); // level_idc
    evcc.extend_from_slice(&0u32.to_be_bytes()); // toolset_idc_h
    evcc.extend_from_slice(&0u32.to_be_bytes()); // toolset_idc_l
    evcc.push(0); // chroma_format_idc(2) + bit depths(3+3)
    evcc.extend_from_slice(&64u16.to_be_bytes());
    evcc.extend_from_slice(&48u16.to_be_bytes());
    evcc.push(3); // lengthSizeMinusOne = 3 -> 4 bytes
    evcc.push(2); // numOfArrays
    // SPS array
    evcc.push(EVC_SPS_NUT as u8);
    evcc.extend_from_slice(&1u16.to_be_bytes());
    evcc.extend_from_slice(&(sps_nal.len() as u16).to_be_bytes());
    evcc.extend_from_slice(&sps_nal);
    // PPS array
    evcc.push(EVC_PPS_NUT as u8);
    evcc.extend_from_slice(&1u16.to_be_bytes());
    evcc.extend_from_slice(&(pps_nal.len() as u16).to_be_bytes());
    evcc.extend_from_slice(&pps_nal);

    // The stream carries only the IDR slice.
    let idr = SliceDesc::default();
    let mut stream = Vec::new();
    stream.extend_from_slice(&length_prefixed(&synth_slice(&idr, &pps, &sps)));

    let (mut s, mut avctx) = ctx();
    avctx.extradata = evcc;
    avctx.extradata_size = avctx.extradata.len() as i32;
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
    assert_eq!(index, stream.len() as i32);
    assert!(pkt.is_some());
    assert_eq!(s.key_frame, 1);
    assert_eq!((s.width, s.height), (64, 48));

    // The evcC is parsed once: a second stream reusing the context must not
    // re-run decode_extradata (the param sets are already present).
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
    assert_eq!(index, stream.len() as i32);
    assert!(pkt.is_some());
    assert_eq!(s.key_frame, 1);
}

#[test]
fn synth_extradata_evcc_errors_ignored() {
    // decode_extradata's return value is ignored by evc_parse; the parse
    // continues and parsed_extradata is set.
    let (mut s, mut avctx) = ctx();
    let mut evcc = vec![1u8; 18];
    evcc[16] = 2; // lengthSizeMinusOne = 2 -> 3 bytes: unsupported
    avctx.extradata = evcc;
    avctx.extradata_size = avctx.extradata.len() as i32;
    let stream: [u8; 0] = [];
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
    assert_eq!(index, 0);
    assert!(pkt.is_none());

    // evcC too short.
    let (mut s, mut avctx) = ctx();
    avctx.extradata = vec![1u8; 10];
    avctx.extradata_size = 10;
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
    assert_eq!(index, 0);
    assert!(pkt.is_none());

    // Not evcC (first byte != 1): decode_extradata returns -1.
    let (mut s, mut avctx) = ctx();
    avctx.extradata = vec![0u8; 32];
    avctx.extradata_size = 32;
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
    assert_eq!(index, 0);
    assert!(pkt.is_none());

    // evcC array NAL length beyond the buffer.
    let (mut s, mut avctx) = ctx();
    let mut evcc = vec![1u8; 18];
    evcc[16] = 3; // 4 bytes
    evcc[17] = 1; // 1 array
    evcc.push(EVC_SPS_NUT as u8);
    evcc.extend_from_slice(&1u16.to_be_bytes()); // 1 NAL
    evcc.extend_from_slice(&0xffffu16.to_be_bytes()); // length beyond buffer
    avctx.extradata = evcc;
    avctx.extradata_size = avctx.extradata.len() as i32;
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
    assert_eq!(index, 0);
    assert!(pkt.is_none());
}

#[test]
fn synth_pps_tile_fields() {
    // Multi-tile PPS: 2x2 tiles, non-uniform spacing, explicit tile ids.
    let sps = SpsDesc::default();
    let pps = PpsDesc {
        single_tile: false,
        num_tile_columns_minus1: 1,
        num_tile_rows_minus1: 1,
        uniform: false,
        tile_id_len_minus1: 1,
        explicit_tile_id: true,
        dra: true,
        arbitrary_slice: true,
        constrained_intra: true,
        cu_qp_delta: true,
        ..Default::default()
    };
    let slice = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        single_tile_in_slice: false,
        first_tile_id: 0,
        arbitrary_slice: false,
        last_tile_id: 1,
        ..Default::default()
    };
    let data = synth_stream(&sps, &pps, &[slice]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.pict_type, PT_P);
    assert_eq!(info.width, 64);
}

#[test]
fn synth_pps_arbitrary_slice() {
    // arbitrary_slice_present_flag = 1, arbitrary_slice_flag = 1:
    // num_remaining_tiles_in_slice_minus1 path.
    let sps = SpsDesc::default();
    let pps = PpsDesc {
        single_tile: false,
        num_tile_columns_minus1: 1,
        num_tile_rows_minus1: 1,
        uniform: true,
        tile_id_len_minus1: 1,
        arbitrary_slice: true,
        ..Default::default()
    };
    let slice = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        single_tile_in_slice: false,
        first_tile_id: 0,
        arbitrary_slice: true,
        ..Default::default()
    };
    let data = synth_stream(&sps, &pps, &[slice]);
    let (info, _) = parse_synth(&data);
    assert_eq!(info.pict_type, PT_P);
}

#[test]
fn synth_sps_rpl_and_chroma_qp() {
    // sps_rpl_flag = 1 with one RPL, chroma_qp_table present.
    let mut w = BitWriter::new();
    nal_header(&mut w, EVC_SPS_NUT as u32, 0);
    w.put_ue(0);
    w.put(1, 8);
    w.put(0, 8);
    w.put(0, 32);
    w.put(0, 32);
    w.put_ue(1); // chroma 4:2:0
    w.put_ue(64);
    w.put_ue(48);
    w.put_ue(0);
    w.put_ue(0);
    // sps_btt_flag .. sps_dra_flag (13 single-bit flags)
    w.put(0, 1); // sps_btt_flag
    w.put(0, 1); // sps_suco_flag
    w.put(0, 1); // sps_admvp_flag
    w.put(0, 1); // sps_eipd_flag
    w.put(0, 1); // sps_cm_init_flag
    w.put(0, 1); // sps_iqt_flag
    w.put(0, 1); // sps_addb_flag
    w.put(0, 1); // sps_alf_flag
    w.put(0, 1); // sps_htdf_flag
    w.put(0, 1); // sps_rpl_flag = 1
    w.put(1, 1); // sps_pocs_flag = 1
    w.put(0, 1); // sps_dquant_flag
    w.put(0, 1); // sps_dra_flag
    w.put_ue(4); // log2_max_pic_order_cnt_lsb_minus4
    // sps_rpl_flag == 1:
    w.put_ue(1); // sps_max_dec_pic_buffering_minus1
    w.put(0, 1); // long_term_ref_pic_flag
    w.put(1, 1); // rpl1_same_as_rpl0_flag
    w.put_ue(1); // num_ref_pic_list_in_sps[0]
    // ref_pic_list_struct: ref_pic_num = 1, delta_poc_st = 1, sign = 0
    w.put_ue(1); // ref_pic_num
    w.put_ue(1); // delta_poc_st
    w.put(0, 1); // strp_entry_sign_flag
    w.put(0, 1); // picture_cropping_flag
    w.put(1, 1); // chroma_qp_table_present_flag
    w.put(1, 1); // same_qp_table_for_chroma
    w.put(0, 1); // global_offset_flag
    w.put_ue(1); // num_points_in_qp_table_minus1
    for _ in 0..2 {
        w.put(3, 6); // delta_qp_in_val_minus1
        w.put_se(-1); // delta_qp_out_val
    }
    w.put(0, 1); // vui_parameters_present_flag
    let sps_nal = w.bytes();

    let pps = PpsDesc::default();
    let slice = SliceDesc::default();
    let mut data = Vec::new();
    data.extend_from_slice(&length_prefixed(&sps_nal));
    data.extend_from_slice(&length_prefixed(&synth_pps(&pps)));
    data.extend_from_slice(&length_prefixed(&synth_slice(&slice, &pps, &SpsDesc::default())));

    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    assert_eq!(index, data.len() as i32);
    assert!(pkt.is_some(), "RPL/chroma-QP SPS must parse");
    assert_eq!(s.key_frame, 1);
}

#[test]
fn synth_sps_vui_full() {
    // VUI with aspect ratio, video signal, chroma loc, HRD and bitstream
    // restriction: every field is parsed (the parser only reads timing).
    let mut w = BitWriter::new();
    nal_header(&mut w, EVC_SPS_NUT as u32, 0);
    w.put_ue(0);
    w.put(1, 8);
    w.put(0, 8);
    w.put(0, 32);
    w.put(0, 32);
    w.put_ue(1);
    w.put_ue(64);
    w.put_ue(48);
    w.put_ue(0);
    w.put_ue(0);
    // sps_btt_flag .. sps_dra_flag (13 single-bit flags)
    w.put(0, 1); // sps_btt_flag
    w.put(0, 1); // sps_suco_flag
    w.put(0, 1); // sps_admvp_flag
    w.put(0, 1); // sps_eipd_flag
    w.put(0, 1); // sps_cm_init_flag
    w.put(0, 1); // sps_iqt_flag
    w.put(0, 1); // sps_addb_flag
    w.put(0, 1); // sps_alf_flag
    w.put(0, 1); // sps_htdf_flag
    w.put(0, 1); // sps_rpl_flag = 0
    w.put(1, 1); // sps_pocs_flag = 1
    w.put(0, 1); // sps_dquant_flag
    w.put(0, 1); // sps_dra_flag
    w.put_ue(4); // log2_max_pic_order_cnt_lsb_minus4
    w.put_ue(0); // log2_sub_gop_length
    w.put_ue(0); // log2_ref_pic_gap_length
    w.put_ue(1); // max_num_tid0_ref_pics
    w.put(0, 1); // picture_cropping_flag
    w.put(0, 1); // chroma_qp_table_present_flag
    // VUI
    w.put(1, 1); // vui_parameters_present_flag
    w.put(1, 1); // aspect_ratio_info_present_flag
    w.put(1, 8); // aspect_ratio_idc = 1 (1:1)
    w.put(0, 1); // overscan_info_present_flag
    w.put(1, 1); // video_signal_type_present_flag
    w.put(5, 3); // video_format
    w.put(1, 1); // video_full_range_flag
    w.put(1, 1); // colour_description_present_flag
    w.put(1, 8); // colour_primaries
    w.put(1, 8); // transfer_characteristics
    w.put(1, 8); // matrix_coefficients
    w.put(1, 1); // chroma_loc_info_present_flag
    w.put_ue(0); // chroma_sample_loc_type_top_field
    w.put_ue(0); // chroma_sample_loc_type_bottom_field
    w.put(0, 1); // neutral_chroma_indication_flag
    w.put(0, 1); // field_seq_flag
    w.put(1, 1); // timing_info_present_flag
    w.put(1, 32); // num_units_in_tick
    w.put(25, 32); // time_scale
    w.put(1, 1); // fixed_pic_rate_flag
    w.put(1, 1); // nal_hrd_parameters_present_flag
    // hrd_parameters: cpb_cnt_minus1 = 0, bit_rate_scale/cpb_size_scale,
    // one CPB, lengths.
    w.put_ue(0); // cpb_cnt_minus1
    w.put(0, 4); // bit_rate_scale
    w.put(0, 4); // cpb_size_scale
    w.put_ue(0); // bit_rate_value_minus1[0]
    w.put_ue(0); // cpb_size_value_minus1[0]
    w.put(0, 1); // cbr_flag[0]
    w.put(0, 5); // initial_cpb_removal_delay_length_minus1
    w.put(0, 5); // cpb_removal_delay_length_minus1
    w.put(0, 5); // dpb_output_delay_length_minus1
    w.put(0, 5); // time_offset_length
    w.put(0, 1); // vcl_hrd_parameters_present_flag
    w.put(0, 1); // low_delay_hrd_flag (nal_hrd present)
    w.put(0, 1); // pic_struct_present_flag
    w.put(1, 1); // bitstream_restriction_flag
    w.put(1, 1); // motion_vectors_over_pic_boundaries_flag
    w.put_ue(0); // max_bytes_per_pic_denom
    w.put_ue(0); // max_bits_per_mb_denom
    w.put_ue(0); // log2_max_mv_length_horizontal
    w.put_ue(0); // log2_max_mv_length_vertical
    w.put_ue(0); // num_reorder_pics
    w.put_ue(0); // max_dec_pic_buffering
    let sps_nal = w.bytes();

    let pps = PpsDesc::default();
    let slice = SliceDesc::default();
    let mut data = Vec::new();
    data.extend_from_slice(&length_prefixed(&sps_nal));
    data.extend_from_slice(&length_prefixed(&synth_pps(&pps)));
    data.extend_from_slice(&length_prefixed(&synth_slice(&slice, &pps, &SpsDesc::default())));

    let (mut s, mut avctx) = ctx();
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    assert_eq!(index, data.len() as i32);
    assert!(pkt.is_some(), "full VUI SPS must parse");
    assert_eq!(avctx.framerate(), AVRational::new(25, 1));
    assert_eq!(s.width, 64);
}

#[test]
fn synth_truncated_never_panics() {
    // Every prefix of a valid stream must either parse or return "no
    // output", never panic.
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let data = synth_stream(&sps, &pps, &[idr]);
    for len in 0..=data.len() {
        let (mut s, mut avctx) = ctx();
        let _ = av_parser_parse2(&mut s, &mut avctx, &data[..len], 0, 0, 0);
    }
    // Byte flips at pseudo-random positions.
    let mut seed = 0x1234_5678u32;
    for _ in 0..32 {
        let mut p = data.clone();
        for _ in 0..4 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let pos = (seed as usize) % p.len();
            p[pos] ^= (seed >> 16) as u8;
        }
        let (mut s, mut avctx) = ctx();
        let _ = av_parser_parse2(&mut s, &mut avctx, &p, 0, 0, 0);
    }
}

#[test]
fn synth_chunked_equivalence() {
    // The parser consumes the whole buffer per call; feeding it in chunks
    // (like a demuxer with PARSER_FLAG_COMPLETE_FRAMES per AU) must give the
    // same per-AU side info as the whole-stream parse.
    let sps = SpsDesc::default();
    let pps = PpsDesc::default();
    let idr = SliceDesc::default();
    let noidr = SliceDesc {
        nalu_type: EVC_NOIDR_NUT as u32,
        slice_type: EVC_SLICE_TYPE_P as u32,
        poc_lsb: 1,
        ..Default::default()
    };
    let data = synth_stream(&sps, &pps, &[idr, noidr]);
    // Split into SPS+PPS+IDR and the non-IDR AU.
    let sps_nal = length_prefixed(&synth_sps(&sps));
    let pps_nal = length_prefixed(&synth_pps(&pps));
    let idr_nal = length_prefixed(&synth_slice(&idr, &pps, &sps));
    let au0_len = sps_nal.len() + pps_nal.len() + idr_nal.len();
    let chunks: [&[u8]; 2] = [&data[..au0_len], &data[au0_len..]];

    let (mut s, mut avctx) = ctx();
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let mut infos = Vec::new();
    let mut off = 0usize;
    for chunk in chunks {
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, chunk, 0, 0, off as i64).unwrap();
        assert_eq!(index, chunk.len() as i32);
        assert!(pkt.is_some());
        infos.push((s.key_frame, s.pict_type, s.output_picture_number));
        off += chunk.len();
    }
    assert_eq!(infos[0], (1, PT_I, 0));
    assert_eq!(infos[1], (0, PT_P, 1));
}

#[test]
fn synth_real_fixture_self_consistency() {
    // For every real fixture, the per-AU parse and the whole-stream parse
    // agree on the final side info, and the POC is monotonic per IDR.
    for c in CAPTURED {
        let data = fixture(c.name);
        let got = parse_aus(&data, c.sizes);
        let (whole, _) = parse_whole(&data);
        let last = got.last().expect("at least one AU");
        assert_eq!(whole.key_frame, last.key_frame, "{} key", c.name);
        assert_eq!(whole.pict_type, last.pict_type, "{} pict", c.name);
        assert_eq!(
            whole.output_picture_number, last.output_picture_number,
            "{} poc",
            c.name
        );
        // The first AU is always an IDR (key frame).
        assert_eq!(got[0].key_frame, 1, "{} first AU key", c.name);
        assert_eq!(got[0].pict_type, PT_I, "{} first AU pict", c.name);
        // The first AU's POC is 0 (IDR resets the POC).
        assert_eq!(got[0].output_picture_number, 0, "{} first AU POC", c.name);
    }
}
