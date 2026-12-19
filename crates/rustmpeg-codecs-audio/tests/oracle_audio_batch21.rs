//! Batch 21 oracle tests: SIPR, AHX and XMA2 audio parsers.
//!
//! Every golden file was produced by driving the real FFmpeg 9.1 C parser
//! through `av_parser_parse2` (`parser_harness.c` compiled against the
//! release/9.1 static libraries). A golden line is
//! `consumed out_size [duration key_frame]` for one parser call; `case ...`
//! lines configure the input chunking and the `AVCodecContext` fields
//! (`block_align`, `bit_rate`) used for that run. The Rust parsers are driven
//! with the exact same protocol (main loop then up to 8 EOF flushes) and must
//! reproduce every line.
//!
//! `sipr_parser` also re-checks that the emitted packets are the original
//! SIPR packets byte-for-byte.

use rustmpeg_codec_core::traits::Parser;
use rustmpeg_codecs_audio::ahx_parser::AhxParser;
use rustmpeg_codecs_audio::sipr_parser::SiprParser;
use rustmpeg_codecs_audio::xma_parser::XmaParser;

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

struct Case {
    chunk: usize,
    block_align: i32,
    bit_rate: i32,
    rows: Vec<Vec<i64>>,
}

fn parse_golden(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("case ") {
            let mut c = Case {
                chunk: 0,
                block_align: 0,
                bit_rate: 0,
                rows: Vec::new(),
            };
            for tok in rest.split_whitespace() {
                let (k, v) = tok.split_once('=').expect("case key=value");
                let v: i32 = v.parse().expect("case value");
                match k {
                    "chunk" => c.chunk = v.max(0) as usize,
                    "block_align" => c.block_align = v,
                    "bit_rate" => c.bit_rate = v,
                    other => panic!("unknown case key {other}"),
                }
            }
            cases.push(c);
        } else {
            let row: Vec<i64> = line
                .split_whitespace()
                .map(|v| v.parse().expect("golden number"))
                .collect();
            cases.last_mut().expect("row before case").rows.push(row);
        }
    }
    cases
}

/// Drive SIPR like `parser_harness.c`; rows are `consumed out_size`.
fn drive_sipr(data: &[u8], chunk: usize, block_align: i32, bit_rate: i32) -> Vec<Vec<i64>> {
    let mut p = SiprParser::new().with_stream_info(block_align, bit_rate);
    let mut rows = Vec::new();
    let mut pos = 0usize;
    let mut calls = 0usize;
    while pos < data.len() {
        let n = if chunk == 0 {
            data.len() - pos
        } else {
            chunk.min(data.len() - pos)
        };
        let (consumed, pkt) = p.parse(&data[pos..pos + n]).unwrap();
        let out = pkt.map_or(0, |p| p.data().len()) as i64;
        rows.push(vec![consumed as i64, out]);
        calls += 1;
        if (consumed == 0 && out == 0) || calls > 1_000_000 {
            break;
        }
        pos += consumed;
    }
    for _ in 0..8 {
        let (consumed, pkt) = p.parse(&[]).unwrap();
        let out = pkt.map_or(0, |p| p.data().len()) as i64;
        rows.push(vec![consumed as i64, out]);
        if consumed == 0 && out == 0 {
            break;
        }
    }
    rows
}

/// Drive AHX like `parser_harness.c`; rows are
/// `consumed out_size duration key_frame`.
fn drive_ahx(data: &[u8], chunk: usize) -> Vec<Vec<i64>> {
    let mut p = AhxParser::new();
    let mut rows = Vec::new();
    let mut pos = 0usize;
    let mut calls = 0usize;
    while pos < data.len() {
        let n = if chunk == 0 {
            data.len() - pos
        } else {
            chunk.min(data.len() - pos)
        };
        let (consumed, pkt) = p.parse(&data[pos..pos + n]).unwrap();
        let out = pkt.map_or(0, |p| p.data().len()) as i64;
        rows.push(vec![
            consumed as i64,
            out,
            i64::from(p.duration),
            i64::from(p.key_frame),
        ]);
        calls += 1;
        if (consumed == 0 && out == 0) || calls > 1_000_000 {
            break;
        }
        pos += consumed;
    }
    for _ in 0..8 {
        let (consumed, pkt) = p.parse(&[]).unwrap();
        let out = pkt.map_or(0, |p| p.data().len()) as i64;
        rows.push(vec![
            consumed as i64,
            out,
            i64::from(p.duration),
            i64::from(p.key_frame),
        ]);
        if consumed == 0 && out == 0 {
            break;
        }
    }
    rows
}

/// Drive XMA2 like `parser_harness.c`; rows are
/// `consumed out_size duration key_frame`.
fn drive_xma(data: &[u8], chunk: usize) -> Vec<Vec<i64>> {
    let mut p = XmaParser::new();
    let mut rows = Vec::new();
    let mut pos = 0usize;
    let mut calls = 0usize;
    while pos < data.len() {
        let n = if chunk == 0 {
            data.len() - pos
        } else {
            chunk.min(data.len() - pos)
        };
        let (consumed, pkt) = p.parse(&data[pos..pos + n]).unwrap();
        let out = pkt.map_or(0, |p| p.data().len()) as i64;
        rows.push(vec![
            consumed as i64,
            out,
            i64::from(p.duration),
            i64::from(p.key_frame),
        ]);
        calls += 1;
        if (consumed == 0 && out == 0) || calls > 1_000_000 {
            break;
        }
        pos += consumed;
    }
    for _ in 0..8 {
        let (consumed, pkt) = p.parse(&[]).unwrap();
        let out = pkt.map_or(0, |p| p.data().len()) as i64;
        rows.push(vec![
            consumed as i64,
            out,
            i64::from(p.duration),
            i64::from(p.key_frame),
        ]);
        if consumed == 0 && out == 0 {
            break;
        }
    }
    rows
}

#[test]
fn sipr_parser_matches_ffmpeg_9_1() {
    let data = load("sipr_parser", "input.bin");
    let cases = parse_golden(include_str!("sipr_parser/golden.txt"));
    assert!(!cases.is_empty());
    for (i, c) in cases.iter().enumerate() {
        let got = drive_sipr(&data, c.chunk, c.block_align, c.bit_rate);
        assert_eq!(
            got, c.rows,
            "sipr case {i}: chunk={} block_align={} bit_rate={}",
            c.chunk, c.block_align, c.bit_rate
        );
    }
}

#[test]
fn ahx_parser_matches_ffmpeg_9_1() {
    let data = load("ahx_parser", "input.bin");
    let cases = parse_golden(include_str!("ahx_parser/golden.txt"));
    assert!(!cases.is_empty());
    for (i, c) in cases.iter().enumerate() {
        let got = drive_ahx(&data, c.chunk);
        assert_eq!(got, c.rows, "ahx case {i}: chunk={}", c.chunk);
    }
}

#[test]
fn xma_parser_matches_ffmpeg_9_1() {
    let data = load("xma_parser", "input.bin");
    let cases = parse_golden(include_str!("xma_parser/golden.txt"));
    assert!(!cases.is_empty());
    for (i, c) in cases.iter().enumerate() {
        let got = drive_xma(&data, c.chunk);
        assert_eq!(got, c.rows, "xma case {i}: chunk={}", c.chunk);
    }
}

#[test]
fn sipr_parser_rebuilds_original_packets() {
    let data = load("sipr_parser", "input.bin");
    assert_eq!(data.len() % 19, 0);
    let mut p = SiprParser::new().with_stream_info(19, 0);
    let mut got = Vec::new();
    for (i, part) in data.chunks(19).enumerate() {
        let (consumed, pkt) = p.parse(part).unwrap();
        assert_eq!(consumed, part.len(), "packet {i}");
        got.extend_from_slice(pkt.unwrap().data());
    }
    assert_eq!(got, data);
}

#[test]
fn ahx_parser_frames_partition_the_stream() {
    let data = load("ahx_parser", "input.bin");
    let mut p = AhxParser::new();
    let mut got = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let (consumed, pkt) = p.parse(&data[pos..]).unwrap();
        if let Some(pkt) = pkt {
            got.extend_from_slice(pkt.data());
        }
        assert!(consumed > 0);
        pos += consumed;
    }
    while let Some(pkt) = p.parse(&[]).unwrap().1 {
        got.extend_from_slice(pkt.data());
    }
    assert_eq!(got, data);
}

#[test]
fn xma_parser_is_pass_through() {
    let data = load("xma_parser", "input.bin");
    let mut p = XmaParser::new();
    for chunk in [1usize, 100, 2047, 2048, 2049, 4096] {
        let mut pos = 0usize;
        while pos < data.len() {
            let n = chunk.min(data.len() - pos);
            let (consumed, pkt) = p.parse(&data[pos..pos + n]).unwrap();
            assert_eq!(consumed, n);
            assert_eq!(pkt.unwrap().data(), &data[pos..pos + n]);
            pos += consumed;
        }
    }
}

#[test]
fn parsers_truncation_never_panics() {
    for (data, step) in [
        (load("sipr_parser", "input.bin"), 7usize),
        (load("ahx_parser", "input.bin"), 61),
        (load("xma_parser", "input.bin"), 509),
    ] {
        for cut in (0..=data.len()).step_by(step) {
            let prefix = &data[..cut];
            let _ = drive_sipr(prefix, 1, 19, 0);
            let _ = drive_ahx(prefix, 1);
            let _ = drive_xma(prefix, 2048);
        }
    }
    // Degenerate SIPR stream info.
    let data = load("sipr_parser", "input.bin");
    for ba in [i32::MIN, -1, 0, 1, 18, 21, 38, i32::MAX] {
        for br in [i32::MIN, -1, 0, 5751, 8000, 12201, i32::MAX] {
            let _ = drive_sipr(&data, 3, ba, br);
        }
    }
    // Garbage fed byte by byte to every parser.
    let mut x = 0x9e37_79b9u32;
    let mut s = SiprParser::new().with_stream_info(19, 8000);
    let mut a = AhxParser::new();
    let mut m = XmaParser::new();
    for _ in 0..3000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let b = [x as u8];
        let _ = s.parse(&b);
        let _ = a.parse(&b);
        let _ = m.parse(&b);
    }
    let _ = s.parse(&[]);
    let _ = a.parse(&[]);
    let _ = m.parse(&[]);
}
