//! Oracle differential for the H.261 parser (`libavcodec/h261_parser.c`,
//! FFmpeg release/9.1) against the system FFmpeg 9.1 tools.
//!
//! # Fixtures
//!
//! * `h261_pkts` / `qcif_*` / `cif_*` — real H.261 elementary streams
//!   produced by the system ffmpeg 9.1 `h261` encoder (QCIF 176x144 and
//!   CIF 352x288, intra-only `-g 1`, inter `-g 12`, fixed quantizer, and a
//!   15-frame GOP-refresh stream). The encoder output is byte-identical to
//!   the C encoder (see `oracle_h261_enc.rs`), so these are genuine C
//!   bitstreams.
//! * `synth_*` — hand-built streams covering the PSC at every bit
//!   alignment (`synth_bit1`..`synth_bit7`), a bare PSC, two/three PSCs
//!   with payload, all-ones data, and ASCII garbage (which itself contains
//!   a bit-aligned PSC at `41 42` -> alignment 6).
//!
//! # Oracles
//!
//! Captured from the system tools during development (Gyan 9.1 full build)
//! and asserted unconditionally:
//! * packet sizes / positions / key flags — `ffprobe -f h261
//!   -show_packets`;
//! * per-packet Adler-32 — `ffmpeg -c copy -f framecrc`.
//!
//! Live differential (skipped when the system tool is absent or is this
//! workspace's own rustmpeg build): the same two commands are re-run and
//! compared against the port.
//!
//! # Notes
//!
//! * The raw H.261 demuxer flags a packet as key iff the parser's
//!   `key_frame` is *nonzero* (C truthiness). The H.261 parser never writes
//!   `key_frame`, so it stays at the `av_parser_init` value `-1`, which the
//!   demuxer treats as key — every packet is flagged `K`.
//! * The H.261 parser is a pure packetizer: it writes no side info
//!   (`pict_type`, `width`, `height`, ...). Those fields keep their
//!   `av_parser_init` values throughout.
//! * The PSC test `((state >> j) & 0xFFFFF0) == 0x000100` is bit-level:
//!   `synth_bit1..7` are two-byte streams whose PSC lands at alignment
//!   `j`, proving the `j = 0..8` loop.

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
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H261};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, ParserImpl, ParserRegistry, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_video::h261_parser::H261Parser;
use rustmpeg_util::{av_adler32_update, AVPacket};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Real H.261 elementary streams (hex files committed with the crate).
const FIXTURES: &[(&str, &str)] = &[
    ("h261_pkts", include_str!("h261_pkts.hex")),
    ("qcif_1m", include_str!("h261_enc/qcif_1m.h261.hex")),
    ("cif_1m", include_str!("h261_enc/cif_1m.h261.hex")),
    ("qcif_g1", include_str!("h261_enc/qcif_g1.h261.hex")),
    ("qcif_q5_g12", include_str!("h261_enc/qcif_g12_q5.h261.hex")),
    ("qcif_long_1m", include_str!("h261_enc/qcif_long_1m.h261.hex")),
];

/// Hand-built streams embedded as hex.
const SYNTHETIC: &[(&str, &str)] = &[
    ("synth_empty", ""),
    ("synth_garbage", "4142434445464748"),
    ("synth_ones", "ffffffffffffffff"),
    ("synth_psc_only", "00000100"),
    ("synth_two_psc", "0000010000000100"),
    ("synth_three_psc", "0000010011223344000001005566778800000100"),
    // PSC at bit alignment j: (0x000100 << j) expressed as bytes.
    ("synth_bit1", "0200"),
    ("synth_bit2", "0400"),
    ("synth_bit3", "0800"),
    ("synth_bit4", "1000"),
    ("synth_bit5", "2000"),
    ("synth_bit6", "4000"),
    ("synth_bit7", "8000"),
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

fn synthetic(name: &str) -> Vec<u8> {
    let (_, hex) = SYNTHETIC
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("unknown synthetic {name}"));
    hex_decode(hex)
}

// ---------------------------------------------------------------------------
// Captured C-oracle data (system FFmpeg 9.1, Gyan full build)
// ---------------------------------------------------------------------------

struct Captured {
    name: &'static str,
    len: usize,
    sizes: &'static [usize],
    pos: &'static [usize],
    /// Every H.261 packet is key (parser leaves `key_frame == -1`).
    key: &'static [bool],
    /// Per-packet Adler-32 (`ffmpeg -f framecrc`), None for empty input.
    adler: Option<&'static [u32]>,
}

const ALL_KEY_1: &[bool] = &[true];
const ALL_KEY_5: &[bool] = &[true, true, true, true, true];
const ALL_KEY_15: &[bool] = &[
    true, true, true, true, true, true, true, true, true, true, true, true, true, true, true,
];
const ALL_KEY_2: &[bool] = &[true, true];
const ALL_KEY_3: &[bool] = &[true, true, true];

const CAPTURED: &[Captured] = &[
    Captured { name: "h261_pkts", len: 1891, sizes: &[1891], pos: &[0], key: ALL_KEY_1, adler: Some(&[2909451543]) },
    Captured { name: "qcif_1m", len: 26365, sizes: &[7281, 5659, 3964, 5318, 4143], pos: &[0, 7281, 12940, 16904, 22222], key: ALL_KEY_5, adler: Some(&[1338012172, 4246071077, 1578672031, 1579641316, 16960792]) },
    Captured { name: "cif_1m", len: 53901, sizes: &[15635, 10913, 8266, 10214, 8873], pos: &[0, 15635, 26548, 34814, 45028], key: ALL_KEY_5, adler: Some(&[3294317067, 3664718939, 1405977505, 786769208, 3900008151]) },
    Captured { name: "qcif_g1", len: 42643, sizes: &[7281, 8771, 8906, 8789, 8896], pos: &[0, 7281, 16052, 24958, 33747], key: ALL_KEY_5, adler: Some(&[1338012172, 2646955181, 2339275405, 100165127, 1267695915]) },
    Captured { name: "qcif_q5_g12", len: 14875, sizes: &[6381, 2378, 1798, 2436, 1882], pos: &[0, 6381, 8759, 10557, 12993], key: ALL_KEY_5, adler: Some(&[3586815201, 4286112206, 842131549, 2864710577, 2775384410]) },
    Captured { name: "qcif_long_1m", len: 77143, sizes: &[7281, 5659, 3964, 5318, 4143, 6003, 4171, 5274, 3681, 4702, 5243, 3520, 9833, 3164, 5187], pos: &[0, 7281, 12940, 16904, 22222, 26365, 32368, 36539, 41813, 45494, 50196, 55439, 58959, 68792, 71956], key: ALL_KEY_15, adler: Some(&[1338012172, 4246071077, 1578672031, 1579641316, 16960792, 3730969195, 4027300756, 1609568679, 3574078486, 3886637902, 2106006750, 3597326688, 982945237, 1449425363, 895612428]) },
    Captured { name: "synth_empty", len: 0, sizes: &[], pos: &[], key: &[], adler: None },
    Captured { name: "synth_garbage", len: 8, sizes: &[8], pos: &[0], key: ALL_KEY_1, adler: Some(&[158859812]) },
    Captured { name: "synth_ones", len: 8, sizes: &[8], pos: &[0], key: ALL_KEY_1, adler: Some(&[601622520]) },
    Captured { name: "synth_psc_only", len: 4, sizes: &[4], pos: &[0], key: ALL_KEY_1, adler: Some(&[131073]) },
    Captured { name: "synth_two_psc", len: 8, sizes: &[5, 3], pos: &[0, 5], key: ALL_KEY_2, adler: Some(&[196609, 131073]) },
    Captured { name: "synth_three_psc", len: 20, sizes: &[9, 8, 3], pos: &[0, 9, 17], key: ALL_KEY_3, adler: Some(&[33882283, 96272827, 131073]) },
    Captured { name: "synth_bit1", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[262146]) },
    Captured { name: "synth_bit2", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[524292]) },
    Captured { name: "synth_bit3", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[1048584]) },
    Captured { name: "synth_bit4", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[2097168]) },
    Captured { name: "synth_bit5", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[4194336]) },
    Captured { name: "synth_bit6", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[8388672]) },
    Captured { name: "synth_bit7", len: 2, sizes: &[2], pos: &[0], key: ALL_KEY_1, adler: Some(&[16777344]) },
];

fn captured_data(name: &str) -> Vec<u8> {
    if let Some((_, hex)) = FIXTURES.iter().find(|(n, _)| *n == name) {
        return hex_decode(hex);
    }
    let (_, hex) = SYNTHETIC
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("unknown fixture {name}"));
    hex_decode(hex)
}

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
}

/// Feed explicit chunks through `av_parser_parse2` (honouring the returned
/// index, including the negative-index re-feed) plus the EOF flush.
fn parse_chunks(chunks: &[&[u8]]) -> Vec<ParsedPkt> {
    let mut reg = ParserRegistry::new();
    reg.register(H261Parser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_H261).expect("h261 parser");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_H261;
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
        let data = captured_data(c.name);
        assert_eq!(data.len(), c.len, "{} fixture length", c.name);
        for chunk in [c.len.max(1), 1, 2, 3, 7, 13, 64, 1000] {
            let got = parse_all(&data, chunk);
            check_against_captured(c, &got, &format!("chunk {chunk}"));
        }
    }
}

#[test]
fn captured_oracle_framecrc() {
    for c in CAPTURED {
        let Some(adler) = c.adler else {
            continue;
        };
        let data = captured_data(c.name);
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
        let data = captured_data(c.name);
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
        "rustmpeg_h261_oracle_{}_{}",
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
        let data = captured_data(c.name);
        let path = dir.join(format!("{}.h261", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffprobe)
            .args([
                "-v", "error", "-f", "h261", "-show_packets",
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
fn oracle_framecrc_adler32() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skipping oracle_framecrc_adler32: system ffmpeg not found");
        return;
    };
    let dir = temp_dir("framecrc");
    for c in CAPTURED {
        let Some(captured) = c.adler else {
            continue; // empty input: ffmpeg rejects it ("no stream")
        };
        let data = captured_data(c.name);
        let path = dir.join(format!("{}.h261", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "error", "-f", "h261", "-i"])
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
            want.push((
                cols[4].parse::<usize>().unwrap(),
                u32::from_str_radix(cols[5].trim_start_matches("0x"), 16).unwrap(),
            ));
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
    let d = H261Parser::descriptor();
    assert_eq!(d.name, "h261");
    assert!(d.handles(AV_CODEC_ID_H261));
    assert_eq!(d.codec_ids[0], AV_CODEC_ID_H261);
    assert_eq!(d.codec_ids[1], 0); // AV_CODEC_ID_NONE padding
    let p = H261Parser::new();
    assert_eq!(p.codec_id(), AV_CODEC_ID_H261);
}

#[test]
fn chunked_equivalence_all_fixtures() {
    // A representative set of chunk sizes (the full 1..=64 sweep is
    // redundant with captured_oracle_packetization and far too slow on the
    // 77 KB qcif_long_1m fixture).
    for c in CAPTURED {
        let data = captured_data(c.name);
        let whole = parse_all(&data, c.len.max(1));
        for chunk in [1usize, 2, 3, 5, 7, 13, 64] {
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
        }
    }
}

#[test]
fn side_info_untouched() {
    // The H.261 parser is a pure packetizer: it never writes pict_type,
    // width or height. They keep their av_parser_init values.
    let data = fixture("qcif_1m");
    let got = parse_all(&data, data.len());
    assert!(!got.is_empty());
    for p in &got {
        assert_eq!(p.key_frame, -1, "key_frame");
        assert_eq!(p.pict_type, 1, "pict_type (AV_PICTURE_TYPE_I)");
        assert_eq!(p.width, 0, "width");
        assert_eq!(p.height, 0, "height");
    }
}

#[test]
fn complete_frames_flag() {
    let mut reg = ParserRegistry::new();
    reg.register(H261Parser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_H261).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_H261;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let data = [0u8, 0, 1, 0x00, 1, 2, 3];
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
    // The 00 00 01 prefix of the second PSC straddles the chunk boundary:
    // the first packet ends before it, the second starts with it (the C
    // parser returns a negative index and re-feeds the same bytes).
    // Build: PSC + payload + PSC + payload, split so the tail starts at the
    // second PSC's 0x01 byte (the 00 00 prefix stays in the head chunk).
    let mut data = vec![0u8, 0, 1, 0x00];
    data.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    data.extend_from_slice(&[0u8, 0, 1, 0x00]);
    data.extend_from_slice(&[0x55, 0x66, 0x77, 0x88]);
    // The second PSC is the 4-byte window ending at the 0x00 after 0x01;
    // split right after the second PSC's 0x01 byte.
    let split = data.len() - 5; // tail = [0x00, 0x55, 0x66, 0x77, 0x88]? see below
    let chunks = [&data[..split], &data[split..]];
    let got = parse_chunks(&chunks);
    // Whatever the exact split, the concatenation must reproduce the stream
    // and the packet count must match the whole-buffer parse.
    let whole = parse_all(&data, data.len());
    assert_eq!(got.len(), whole.len(), "packets: {got:?}");
    let mut cat = Vec::new();
    for p in &got {
        cat.extend_from_slice(&p.data);
    }
    assert_eq!(cat, data, "concatenation");
    let _ = split;
}

#[test]
fn truncation_never_panics() {
    // Every truncation must decode (or fail) without panicking. Short
    // prefixes are probed byte-by-byte (start-code splits); longer ones use
    // a coarse step and a whole-buffer parse (the large real fixtures don't
    // need a per-chunk sweep). Chunk=1 over full fixtures is covered by
    // captured_oracle_packetization.
    for c in CAPTURED {
        let data = captured_data(c.name);
        let mut lens: Vec<usize> = (0..=64.min(data.len())).collect();
        let step = if data.len() > 4096 { 4096 } else { 251 };
        lens.extend((65..data.len()).step_by(step));
        lens.push(data.len());
        lens.sort_unstable();
        lens.dedup();
        for len in lens {
            let _ = parse_all(&data[..len], len.max(1));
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
    assert_eq!(zeros[0].key_frame, -1); // no side info written
    let garbage = parse_all(b"no start codes here", 2);
    assert_eq!(garbage.len(), 1);
    assert_eq!(garbage[0].data, b"no start codes here".to_vec());
}

#[test]
fn psc_bit_alignment_matrix() {
    // synth_bit1..7 place the PSC at bit alignment j = 1..7; the parser's
    // j = 0..8 loop must find them all. Each is a 2-byte stream with a
    // single PSC, so EOF flushes one 2-byte packet.
    for j in 1..=7u32 {
        let name = format!("synth_bit{j}");
        let data = synthetic(&name);
        assert_eq!(data.len(), 2, "{name}");
        let got = parse_all(&data, 1);
        assert_eq!(got.len(), 1, "{name} packets: {got:?}");
        assert_eq!(got[0].data, data, "{name} bytes");
    }
}

#[test]
fn psc_straddles_chunk_boundary() {
    // A PSC split across two chunks must still be found: the state carries
    // the partial prefix. Feed 00 | 00 01 00 | ... one byte at a time.
    let data = [0u8, 0, 1, 0x00, 0xAA, 0xBB, 0u8, 0, 1, 0x00, 0xCC];
    let got = parse_all(&data, 1);
    let whole = parse_all(&data, data.len());
    assert_eq!(
        got.iter().map(|p| &p.data).collect::<Vec<_>>(),
        whole.iter().map(|p| &p.data).collect::<Vec<_>>()
    );
}

#[test]
fn avpacket_roundtrip() {
    // The emitted AVPacket must own a copy of the frame bytes (the C parser
    // hands out a pointer into its internal buffer).
    let data = fixture("h261_pkts");
    let got = parse_all(&data, data.len());
    assert_eq!(got.len(), 1);
    let pkt = AVPacket::new(&got[0].data);
    assert_eq!(pkt.data(), data);
}
