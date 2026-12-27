//! IPU parser oracle tests — `rustmpeg_codecs_video::ipu_parser` (literal
//! port of `libavcodec/ipu_parser.c`, FFmpeg release/9.1).
//!
//! # Fixtures
//!
//! Two families, all embedded as hex:
//!
//! * **Parser fixtures** (`PARSER_FIXTURES`) — arbitrary-payload elementary
//!   streams that exercise the frame splitter: single / multiple frames,
//!   empty frames (`00 00 01 B0` back-to-back), an embedded start code
//!   (early split), no start code (EOF flush), a trailing partial start
//!   code, a start code in the middle, many tiny frames, a frame larger
//!   than the demuxer's default `raw_packet_size` (1024), and a frame
//!   boundary landing mid-start-code.
//! * **Decode fixtures** (`DECODE_FIXTURES`) — *real, decodable* IPU
//!   elementary streams (flags byte + per-MB header + 6 intra blocks of
//!   `DC size 0` + `EOB`, then the trailing `00 00 01 B0`). These are
//!   verified to decode with the system ffmpeg 9.1 (`-f null`, rc 0) and
//!   produce deterministic `-f framecrc` checksums. They cover 16x16,
//!   32x32, 48x16, 16x32, an odd 20x20, multiple frames, the
//!   `intraquant` (MB_TYPE_QUANT) path, the `flags & 4` skip-bit path, and
//!   the `flags & 0x80` MPEG-1-intra path.
//!
//! Every elementary stream is wrapped in the 16-byte `.ipu` container
//! header (`ipum` + u32le + u16le width + u16le height + u32le nb_frames)
//! for the live tools.
//!
//! # Oracles
//!
//! * **Captured** (asserted unconditionally): per-packet
//!   `(size, file_pos, duration)` from `ffprobe -f ipu -show_packets`, and
//!   per-frame `framecrc` lines from `ffmpeg -f ipu -i … -f framecrc`.
//!   Captured from the system Gyan FFmpeg 9.1 full build. The Rust parser
//!   is checked against the *packet bytes* (the contiguous elementary
//!   stream slices), which is stronger than the sizes alone.
//! * **Live ffprobe 9.1** (skipped when no non-rustmpeg `ffprobe` is on
//!   `PATH`): re-runs `ffprobe -f ipu -show_packets` and compares
//!   `(size, pos, duration)` against the capture, for several
//!   `-raw_packet_size` values (proving the boundaries are chunk-independent).
//! * **Live ffmpeg 9.1** (skipped when no non-rustmpeg `ffmpeg` is on
//!   `PATH`): re-runs the decode (`-f null`, rc 0) and the `framecrc`
//!   checksums for the decode fixtures.
//!
//! # What is actually under test
//!
//! The parser's frame splitting (`ffprobe -show_packets` uses the C IPU
//! parser) is the primary oracle. The `framecrc` checksums validate that
//! the fixtures are genuine IPU streams and that the decode is
//! deterministic; they exercise the *decoder*, not the parser, and are a
//! fixture-validity / determinism oracle. The Rust-side packet-byte
//! comparison is the direct check of the ported parser.
//!
//! # Notes
//!
//! * The IPU start code is a **trailing** delimiter: `next = i + 1` keeps
//!   `00 00 01 B0` inside the frame it terminates, so the next frame begins
//!   immediately after it. Packet `pos` values include the 16-byte
//!   container header; the Rust parser sees only the elementary stream.
//! * `ffprobe` reports `duration = 1` for every packet (the parser sets
//!   `s->duration = 1`) and flags every packet `K` (the parser leaves
//!   `key_frame` at its `-1` init value, which the demuxer treats as key).
//! * The `framecrc` `#software`/`#tb`/… header lines are build-specific and
//!   are *not* compared; only the per-frame lines are.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::unreadable_literal
)]

use std::process::Command;

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_IPU};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, AVCodecParserContext, ParserImpl, ParserRegistry,
    PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_video::ipu_parser::IpuParser;
use rustmpeg_util::AVPacket;

/// `AV_PICTURE_TYPE_NONE` (`libavutil/frame.h`).
const PT_NONE: i32 = 0;

// ===========================================================================
// helpers
// ===========================================================================

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

/// Locate a system tool, walking `PATH` in order and skipping this workspace's
/// own CLI shims (any binary whose `-version` mentions `rustmpeg`).
fn system_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let text = format!("{stdout}{stderr}");
        if text.contains("rustmpeg") {
            continue;
        }
        if text.contains(&format!("{name} version")) {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg_ipu_parser_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The 16-byte `.ipu` container header + elementary stream.
fn ipu_container(width: u32, height: u32, nb_frames: u32, es: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(16 + es.len());
    v.extend_from_slice(b"ipum");
    v.extend_from_slice(&1u32.to_le_bytes());
    v.extend_from_slice(&(width as u16).to_le_bytes());
    v.extend_from_slice(&(height as u16).to_le_bytes());
    v.extend_from_slice(&nb_frames.to_le_bytes());
    v.extend_from_slice(es);
    v
}

// ===========================================================================
// Rust parser driver
// ===========================================================================

/// Parser driver over the public `av_parser_init` / `av_parser_parse2` API.
struct Driver {
    s: AVCodecParserContext,
    avctx: AVCodecContext,
}

impl Driver {
    fn new() -> Self {
        let mut reg = ParserRegistry::new();
        reg.register(IpuParser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_IPU).expect("ipu parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_IPU;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        Self { s, avctx }
    }

    fn feed(&mut self, data: &[u8]) -> (i32, Option<AVPacket>) {
        let pos = self.s.cur_offset;
        av_parser_parse2(&mut self.s, &mut self.avctx, data, 0, 0, pos).expect("parse")
    }

    /// Feed `data` in `chunk`-sized pieces (honouring the returned index,
    /// including the negative-index re-feed), then EOF; return every emitted
    /// packet as `(bytes, duration, pict_type)`.
    fn parse_all(&mut self, data: &[u8], chunk: usize) -> Vec<(Vec<u8>, i32, i32)> {
        let mut out = Vec::new();
        let chunk = chunk.max(1);
        for piece in data.chunks(chunk) {
            let mut pos = 0usize;
            let mut guard = 0usize;
            loop {
                guard += 1;
                assert!(guard < 1000, "parse loop did not converge");
                let (index, pkt) = self.feed(&piece[pos..]);
                let has_pkt = pkt.is_some();
                if let Some(p) = pkt {
                    out.push((p.data().to_vec(), self.s.duration, self.s.pict_type));
                }
                if index > 0 {
                    pos += index as usize;
                } else if !has_pkt {
                    break;
                }
                if pos >= piece.len() {
                    break;
                }
            }
        }
        for _ in 0..4 {
            let (index, pkt) = self.feed(&[]);
            let has_pkt = pkt.is_some();
            if let Some(p) = pkt {
                out.push((p.data().to_vec(), self.s.duration, self.s.pict_type));
            }
            if index > 0 || !has_pkt {
                break;
            }
        }
        out
    }
}

// ===========================================================================
// fixtures
// ===========================================================================

/// One fixture: the elementary stream (hex) and the captured ffprobe
/// packets `(size, file_pos, duration)`. `framecrc` holds the per-frame
/// lines (no `#` header) for the decodable fixtures, else `None`.
pub struct Fixture {
    pub name: &'static str,
    pub w: u32,
    pub h: u32,
    pub nf: u32,
    pub es: &'static str,
    pub packets: &'static [(i32, i32, i32)],
    pub framecrc: Option<&'static str>,
}


// Auto-generated from fixtures.json (ffprobe 9.1 / ffmpeg 9.1 captures).
// Each fixture: (name, width, height, nb_frames, es_hex, packets, framecrc).
// packets: (size, file_pos, duration); file_pos includes the 16-byte .ipu header.
// framecrc: only the per-frame lines (no '#' header), None for parser-only fixtures.

pub const PARSER_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "single", w: 16, h: 16, nf: 1, es: "80010203000001b0",
        packets: &[(8, 16, 1)],
        framecrc: None,
    },
    Fixture {
        name: "two", w: 16, h: 16, nf: 2, es: "80010203000001b081040506000001b0",
        packets: &[(8, 16, 1), (8, 24, 1)],
        framecrc: None,
    },
    Fixture {
        name: "three", w: 16, h: 16, nf: 3, es: "8001000001b0810203000001b082040506000001b0",
        packets: &[(6, 16, 1), (7, 22, 1), (8, 29, 1)],
        framecrc: None,
    },
    Fixture {
        name: "empty_frames", w: 16, h: 16, nf: 3, es: "000001b0000001b0000001b0",
        packets: &[(4, 16, 1), (4, 20, 1), (4, 24, 1)],
        framecrc: None,
    },
    Fixture {
        name: "embedded_sc", w: 16, h: 16, nf: 2, es: "80000001b00909000001b0",
        packets: &[(5, 16, 1), (6, 21, 1)],
        framecrc: None,
    },
    Fixture {
        name: "nosc", w: 16, h: 16, nf: 1, es: "8001020304050607",
        packets: &[(8, 16, 1)],
        framecrc: None,
    },
    Fixture {
        name: "partial_sc", w: 16, h: 16, nf: 1, es: "80010203000001",
        packets: &[(7, 16, 1)],
        framecrc: None,
    },
    Fixture {
        name: "sc_in_mid", w: 16, h: 16, nf: 2, es: "800102000001b0030405000001b0",
        packets: &[(7, 16, 1), (7, 23, 1)],
        framecrc: None,
    },
    Fixture {
        name: "many", w: 16, h: 16, nf: 8, es: "8000000001b08101000001b08202000001b08303000001b08404000001b08505000001b08606000001b08707000001b0",
        packets: &[(6, 16, 1), (6, 22, 1), (6, 28, 1), (6, 34, 1), (6, 40, 1), (6, 46, 1), (6, 52, 1), (6, 58, 1)],
        framecrc: None,
    },
    Fixture {
        name: "large", w: 16, h: 16, nf: 2, es: concat!(
            "80030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299",
            "a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d",
            "444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1",
            "e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e85",
            "8c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b2229",
            "30373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cd",
            "d4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71",
            "787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e15",
            "1c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9",
            "c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d",
            "646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01",
            "080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5",
            "acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b4249",
            "50575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6ed",
            "f4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91",
            "989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e35",
            "3c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9",
            "e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d",
            "848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21",
            "282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5",
            "ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b6269",
            "70777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d",
            "141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1",
            "b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e55",
            "5c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f9",
            "00070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969d",
            "a4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41",
            "484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5",
            "ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b8289",
            "90979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d",
            "343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1",
            "d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e75",
            "7c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b1219",
            "20272e353c434a51585f666d747b828990979ea5ac000001b08109000001b0"),
        packets: &[(2005, 16, 1), (6, 2021, 1)],
        framecrc: None,
    },
    Fixture {
        name: "boundary", w: 16, h: 16, nf: 2, es: "8001020304000001b08105060708000001b0",
        packets: &[(9, 16, 1), (9, 25, 1)],
        framecrc: None,
    },
];

pub const DECODE_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "dec_16x16", w: 16, h: 16, nf: 1, es: "00ca529110000001b0",
        packets: &[(9, 16, 1)],
        framecrc: Some("0,          0,          0,        1,      384, 0x6870c000"),
    },
    Fixture {
        name: "dec_16x16_f80", w: 16, h: 16, nf: 1, es: "80ca529110000001b0",
        packets: &[(9, 16, 1)],
        framecrc: Some("0,          0,          0,        1,      384, 0x6870c000"),
    },
    Fixture {
        name: "dec_32x32", w: 32, h: 32, nf: 1, es: "00ca529117294a445ca529117294a444000001b0",
        packets: &[(20, 16, 1)],
        framecrc: Some("0,          0,          0,        1,     1536, 0x071e002d"),
    },
    Fixture {
        name: "dec_48x16", w: 48, h: 16, nf: 1, es: "00ca529117294a445ca5291100000001b0",
        packets: &[(17, 16, 1)],
        framecrc: Some("0,          0,          0,        1,     1152, 0x6bff401e"),
    },
    Fixture {
        name: "dec_16x32", w: 16, h: 32, nf: 1, es: "00ca529117294a4440000001b0",
        packets: &[(13, 16, 1)],
        framecrc: Some("0,          0,          0,        1,      768, 0xe1c0800f"),
    },
    Fixture {
        name: "dec_odd", w: 20, h: 20, nf: 1, es: "00ca529117294a445ca529117294a444000001b0",
        packets: &[(20, 16, 1)],
        framecrc: Some("0,          0,          0,        1,      600, 0x3aa02c0f"),
    },
    Fixture {
        name: "dec_multi", w: 16, h: 16, nf: 3, es: "00ca529110000001b000ca529110000001b000ca529110000001b0",
        packets: &[(9, 16, 1), (9, 25, 1), (9, 34, 1)],
        framecrc: Some("0,          0,          0,        1,      384, 0x6870c000\n0,          1,          1,        1,      384, 0x6870c000\n0,          2,          2,        1,      384, 0x6870c000"),
    },
    Fixture {
        name: "dec_intraquant", w: 16, h: 16, nf: 1, es: "0043294a4440000001b0",
        packets: &[(10, 16, 1)],
        framecrc: Some("0,          0,          0,        1,      384, 0x6870c000"),
    },
    Fixture {
        name: "dec_skipbit", w: 16, h: 16, nf: 1, es: "04a5294888000001b0",
        packets: &[(9, 16, 1)],
        framecrc: Some("0,          0,          0,        1,      384, 0x6870c000"),
    },
];

// ===========================================================================
// captured-oracle tests (no external tools required)
// ===========================================================================

/// Drive the Rust parser over `fx` and verify every emitted packet is the
/// expected contiguous elementary-stream slice with the captured size,
/// duration (1) and pict_type (NONE). `chunk` is the feed piece size.
fn check_rust(fx: &Fixture, chunk: usize) -> Vec<(Vec<u8>, i32, i32)> {
    let es = hex_decode(fx.es);
    let mut d = Driver::new();
    let got = d.parse_all(&es, chunk);
    assert_eq!(
        got.len(),
        fx.packets.len(),
        "{}: packet count (chunk {chunk})",
        fx.name
    );
    let mut cum = 0usize;
    for (i, (bytes, dur, pt)) in got.iter().enumerate() {
        let (size, _pos, edur) = fx.packets[i];
        assert_eq!(*dur, edur, "{}: packet {i} duration", fx.name);
        assert_eq!(*pt, PT_NONE, "{}: packet {i} pict_type", fx.name);
        assert_eq!(
            bytes.len(),
            size as usize,
            "{}: packet {i} size (chunk {chunk})",
            fx.name
        );
        assert_eq!(
            bytes.as_slice(),
            &es[cum..cum + size as usize],
            "{}: packet {i} bytes (chunk {chunk})",
            fx.name
        );
        cum += size as usize;
    }
    // The parser reassembles the whole elementary stream: contiguous frames.
    assert_eq!(cum, es.len(), "{}: total bytes consumed", fx.name);
    got
}

/// Every parser fixture: the Rust parser reproduces the captured ffprobe
/// packets byte-for-byte.
#[test]
fn parser_fixtures_match_captured() {
    for fx in PARSER_FIXTURES {
        check_rust(fx, fx.es.len().max(1));
    }
}

/// Every decode fixture: same packet check (they are real IPU streams, so
/// the parser must split them identically too).
#[test]
fn decode_fixtures_match_captured() {
    for fx in DECODE_FIXTURES {
        check_rust(fx, fx.es.len().max(1));
        // The decode fixtures are the ones carrying a captured framecrc.
        assert!(fx.framecrc.is_some(), "{}: framecrc capture", fx.name);
    }
}

/// The frame boundaries are independent of the feed chunk size: the parser
/// reassembles across `ff_combine_frame` buffering. Sweep small chunk sizes
/// (including 1-byte feeds, which exercise the EOF negative-index re-feed).
#[test]
fn chunk_size_independence() {
    let chunks = [1usize, 2, 3, 5, 7, 13, 1024, usize::MAX];
    for fx in PARSER_FIXTURES.iter().chain(DECODE_FIXTURES.iter()) {
        let es = hex_decode(fx.es);
        let whole = check_rust(fx, es.len().max(1));
        for &chunk in &chunks {
            let mut d = Driver::new();
            let got = d.parse_all(&es, chunk);
            assert_eq!(
                got.iter().map(|x| &x.0).collect::<Vec<_>>(),
                whole.iter().map(|x| &x.0).collect::<Vec<_>>(),
                "{}: chunk {chunk}",
                fx.name
            );
            assert_eq!(
                got.iter().map(|x| x.1).collect::<Vec<_>>(),
                whole.iter().map(|x| x.1).collect::<Vec<_>>(),
                "{}: chunk {chunk} duration",
                fx.name
            );
        }
    }
}

// ===========================================================================
// live ffprobe 9.1 oracle
// ===========================================================================

/// `ffprobe -f ipu -show_packets`, parsed to `(size, pos, duration)`.
fn ffprobe_packets(ffprobe: &std::path::Path, path: &std::path::Path, rps: Option<u32>) -> Vec<(i32, i32, i32)> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "-v".into(), "error".into(), "-f".into(), "ipu".into(),
        "-show_packets".into(), "-of".into(), "default=nw=1".into(),
    ];
    if let Some(rps) = rps {
        args.push("-raw_packet_size".into());
        args.push(rps.to_string().into());
    }
    args.push(path.as_os_str().into());
    let out = Command::new(ffprobe).args(&args).output().expect("ffprobe spawn");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = Vec::new();
    let (mut size, mut pos, mut dur) = (None, None, None);
    for line in text.lines() {
        if line.starts_with("codec_type=") {
            if let (Some(s), Some(p), Some(d)) = (size, pos, dur) {
                res.push((s, p, d));
            }
            size = None;
            pos = None;
            dur = None;
        } else if let Some((k, v)) = line.split_once('=') {
            match k {
                "size" => size = v.parse().ok(),
                "pos" => pos = v.parse().ok(),
                "duration" => dur = v.parse().ok(),
                _ => {}
            }
        }
    }
    if let (Some(s), Some(p), Some(d)) = (size, pos, dur) {
        res.push((s, p, d));
    }
    res
}

/// Live ffprobe 9.1: re-run `-show_packets` for every fixture and compare
/// `(size, pos, duration)` against the capture, for several
/// `-raw_packet_size` values (the boundaries must be chunk-independent).
#[test]
fn ffprobe_live_oracle() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping live oracle");
        return;
    };
    let dir = temp_dir("oracle");
    let mut checked = 0;
    for fx in PARSER_FIXTURES.iter().chain(DECODE_FIXTURES.iter()) {
        let es = hex_decode(fx.es);
        let path = dir.join(format!("{}.ipu", fx.name));
        std::fs::write(&path, ipu_container(fx.w, fx.h, fx.nf, &es)).unwrap();
        for rps in [None, Some(1), Some(3), Some(7), Some(1024)] {
            let got = ffprobe_packets(&ffprobe, &path, rps);
            assert_eq!(
                got, fx.packets,
                "{}: ffprobe packets (raw_packet_size {rps:?})",
                fx.name
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "no fixtures checked");
    eprintln!("ffprobe oracle: {checked} fixtures checked");
}

// ===========================================================================
// live ffmpeg 9.1 decode oracle
// ===========================================================================

/// Run `ffmpeg -f ipu -i path -f null -` (decode) and `-f framecrc -`.
/// Returns `(decode_ok, frame_lines)` where `frame_lines` is the per-frame
/// framecrc text (no `#` header).
fn ffmpeg_decode_and_framecrc(ffmpeg: &std::path::Path, path: &std::path::Path) -> (bool, String) {
    let dec = Command::new(ffmpeg)
        .args(["-v", "error", "-f", "ipu", "-i"])
        .arg(path)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg decode spawn");
    let crc = Command::new(ffmpeg)
        .args(["-v", "error", "-f", "ipu", "-i"])
        .arg(path)
        .args(["-f", "framecrc", "-"])
        .output()
        .expect("ffmpeg framecrc spawn");
    let text = String::from_utf8_lossy(&crc.stdout);
    let lines: Vec<&str> = text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    (
        dec.status.success() && crc.status.success(),
        lines.join("\n"),
    )
}

/// Live ffmpeg 9.1: the decode fixtures must decode cleanly (`-f null` rc 0)
/// and reproduce the captured per-frame `framecrc` checksums.
#[test]
fn ffmpeg_live_decode_oracle() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("ffmpeg not found on PATH; skipping live decode oracle");
        return;
    };
    let dir = temp_dir("decode");
    let mut checked = 0;
    for fx in DECODE_FIXTURES {
        let es = hex_decode(fx.es);
        let path = dir.join(format!("{}.ipu", fx.name));
        std::fs::write(&path, ipu_container(fx.w, fx.h, fx.nf, &es)).unwrap();
        let (ok, lines) = ffmpeg_decode_and_framecrc(&ffmpeg, &path);
        assert!(ok, "{}: ffmpeg decode failed", fx.name);
        assert_eq!(
            lines,
            fx.framecrc.expect("decode fixture framecrc"),
            "{}: framecrc mismatch",
            fx.name
        );
        checked += 1;
    }
    assert!(checked > 0, "no fixtures checked");
    eprintln!("ffmpeg decode oracle: {checked} fixtures checked");
}

// ===========================================================================
// framework / flag / edge-case tests
// ===========================================================================

/// `PARSER_FLAG_COMPLETE_FRAMES` bypasses the scan: the whole input is one
/// packet, and no buffering occurs (a second identical call re-emits it).
#[test]
fn complete_frames_flag() {
    let mut reg = ParserRegistry::new();
    reg.register(IpuParser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_IPU).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_IPU;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let data = [0x80, 1, 2, 3, 0, 0, 1, 0xB0, 9, 9];
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
    assert_eq!(index, data.len() as i32);
    assert_eq!(pkt.unwrap().data(), &data[..]);
    assert_eq!(s.pict_type, PT_NONE);
    assert_eq!(s.duration, 1);
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 10).unwrap();
    assert_eq!(index, data.len() as i32);
    assert_eq!(pkt.unwrap().data(), &data[..]);
}

/// The descriptor: codec-id list zero-padded to 7, name, `handles()`.
#[test]
fn descriptor_and_codec_id() {
    let d = IpuParser::descriptor();
    assert_eq!(d.name, "ipu");
    assert_eq!(d.codec_ids[0], AV_CODEC_ID_IPU);
    for &id in &d.codec_ids[1..] {
        assert_eq!(id, rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE);
    }
    assert!(d.handles(AV_CODEC_ID_IPU));
    assert!(!d.handles(rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264));
    let mut p = IpuParser::new();
    assert_eq!(p.codec_id(), AV_CODEC_ID_IPU);
    p.close();
}

/// `pict_type = NONE` and `duration = 1` are written on *every* parse call,
/// including calls that emit no packet (buffering) and the empty EOF call.
#[test]
fn pict_type_duration_every_call() {
    let mut d = Driver::new();
    // Buffered call (no start code): no packet, but the fields are written.
    let (index, pkt) = d.feed(b"garbage");
    assert_eq!(index, 7);
    assert!(pkt.is_none());
    assert_eq!(d.s.pict_type, PT_NONE);
    assert_eq!(d.s.duration, 1);
    // Empty EOF call flushes the buffered garbage: a packet is emitted
    // (index 0, the parser's END_NOT_FOUND clamped), fields still written.
    let (index, pkt) = d.feed(&[]);
    assert_eq!(index, 0);
    let pkt = pkt.expect("EOF flush emits the buffered garbage");
    assert_eq!(pkt.data(), b"garbage");
    assert_eq!(d.s.pict_type, PT_NONE);
    assert_eq!(d.s.duration, 1);
}

/// Empty input and garbage (no start code) edge cases through the framework.
#[test]
fn empty_and_garbage() {
    let mut d = Driver::new();
    assert!(d.parse_all(&[], 1).is_empty());
    // Garbage is buffered and flushed at EOF as one packet.
    let garbage = b"no start codes here";
    let got = d.parse_all(garbage, 2);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].0, garbage);
    assert_eq!(got[0].1, 1);
    assert_eq!(got[0].2, PT_NONE);
}

/// A wrong codec id is rejected by `av_parser_parse2` (the framework asserts
/// the codec id is one of the parser's).
#[test]
fn wrong_codec_id_rejected() {
    let mut reg = ParserRegistry::new();
    reg.register(IpuParser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_IPU).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    assert!(av_parser_parse2(&mut s, &mut avctx, &[0x80], 0, 0, 0).is_err());
}
