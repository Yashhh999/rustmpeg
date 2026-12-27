//! Oracle differential for the DNxHD / VC-3 / DNxHR parser
//! (`libavcodec/dnxhd_parser.c`, FFmpeg release/9.1) against the system
//! FFmpeg 9.1 tools.
//!
//! # Fixtures
//!
//! * `hq256` / `sq256` / `lb256` / `hqx256` / `444256` — real DNxHR
//!   elementary streams produced by the system ffmpeg `dnxhd` encoder
//!   (`-f dnxhd` raw muxer) at 256x120, 3 frames each, exercising the
//!   variable-size CIDs 1270..1274 (`packet_scale` path) and the DNxHR
//!   header prefix (`00 00 02 80 03 XX`).
//! * `std1080_trunc` / `std720_trunc` / `ilace1080_trunc` — the first 512
//!   bytes of real DNxHD streams (CIDs 1253 / 1252 / 1242, the fixed
//!   `frame_size` path; the interlaced CID is 2 coding units).
//! * `std444_trunc` — synthesized `00 00 02 80 02 XX` (DNXHD_HEADER_444)
//!   header with CID 1256.
//! * `unkcid` / `cid0` — CID 9999 / CID 0 (no frame size ever resolved).
//! * `badoff` — DNxHR data_offset 0x0281 (not a multiple of 4, prefix
//!   never matches).
//! * `off29c` — DNxHR data_offset 0x029c (mb_height 75 > 68 header size).
//! * `nohdr` / `hdronly` — garbage only / garbage + a bare 6-byte prefix.
//! * Derived in-test: `garbage` (100 garbage bytes + a frame — the leading
//!   garbage is *included* in the emitted packet), `trail` (frame +
//!   trailing garbage), `trunchr` (truncated frame), and the
//!   `std*_zero` full frames (real header + zero payload to the exact
//!   CID frame size).
//!
//! # Oracles
//!
//! Captured from the system tools during development (Gyan 9.1 full build)
//! and asserted unconditionally:
//! * packet sizes / positions / key flags — `ffprobe -f dnxhd
//!   -show_packets`;
//! * per-packet Adler-32 — `ffmpeg -f dnxhd -i .. -c copy -f framecrc -`
//!   (the framecrc muxer hashes with `av_adler32_update(0, ..)`, *not*
//!   CRC-32).
//!
//! Live differential (skipped when the system tool is absent or is this
//! workspace's own rustmpeg build): the same commands are re-run and
//! compared against the port.
//!
//! # Notes
//!
//! * The raw dnxhd demuxer flags a packet as key iff the parser's
//!   `key_frame` is *nonzero* (C truthiness); the dnxhd parser never sets
//!   it, so the `av_parser_init` default `-1` flags every packet key.
//! * Two truncated frames fed as one stream merge into a single packet
//!   (the first header wins, the rest is payload) — correct C behavior.
//! * `av_parser_parse2` costs ~1ms/call in debug builds (AVOption lookups
//!   in the core framework), so the exhaustive chunked sweep uses the
//!   direct `dnxhd_find_frame_end` driver and the framework is used for
//!   whole-buffer comparisons.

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
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DNXHD};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, ParserRegistry, AVCodecParserContext,
};
use rustmpeg_codecs_video::dnxhd_parser::{
    dnxhd_find_frame_end, ff_dnxhd_check_header_prefix, ff_dnxhd_check_header_prefix_hr,
    ff_dnxhd_get_frame_size, ff_dnxhd_get_hr_frame_size, ff_dnxhd_parse_header_prefix,
    ff_dnxhd_parser, DnxhdParser,
};
use rustmpeg_util::av_adler32_update;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

/// `picture_type` values (libavutil/frame.h).
const PT_I: i32 = 1;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const FIXTURES: &[(&str, &str)] = &[
    ("hq256", include_str!("dnxhd_parser/hq256.hex")),
    ("lb256", include_str!("dnxhd_parser/lb256.hex")),
    ("sq256", include_str!("dnxhd_parser/sq256.hex")),
    ("hqx256", include_str!("dnxhd_parser/hqx256.hex")),
    ("444256", include_str!("dnxhd_parser/444256.hex")),
    ("std1080_trunc", include_str!("dnxhd_parser/std1080_trunc.hex")),
    ("std720_trunc", include_str!("dnxhd_parser/std720_trunc.hex")),
    ("ilace1080_trunc", include_str!("dnxhd_parser/ilace1080_trunc.hex")),
    ("std444_trunc", include_str!("dnxhd_parser/std444_trunc.hex")),
    ("unkcid", include_str!("dnxhd_parser/unkcid.hex")),
    ("cid0", include_str!("dnxhd_parser/cid0.hex")),
    ("badoff", include_str!("dnxhd_parser/badoff.hex")),
    ("off29c", include_str!("dnxhd_parser/off29c.hex")),
    ("nohdr", include_str!("dnxhd_parser/nohdr.hex")),
    ("hdronly", include_str!("dnxhd_parser/hdronly.hex")),
];

fn hex_decode(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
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
struct Pkt {
    size: usize,
    pos: usize,
    key: bool,
}

#[derive(Clone, Copy)]
struct Captured {
    name: &'static str,
    len: usize,
    packets: &'static [Pkt],
    /// Per-packet Adler-32 (`av_adler32_update(0, ..)`), None when the
    /// framecrc muxer produced no line.
    adler: Option<&'static [u32]>,
}

const fn pkt(size: usize, pos: usize) -> Pkt {
    Pkt { size, pos, key: true }
}

const CAPTURED: &[Captured] = &[
    Captured {
        name: "hq256",
        len: 49152,
        packets: &[pkt(16384, 0), pkt(16384, 16384), pkt(16384, 32768)],
        adler: Some(&[0x0f2b0deb, 0x879ae4a4, 0xb89a0287]),
    },
    Captured {
        name: "lb256",
        len: 24576,
        packets: &[pkt(8192, 0), pkt(8192, 8192), pkt(8192, 16384)],
        adler: Some(&[0xffcb577a, 0x97937850, 0xab8462bd]),
    },
    Captured {
        name: "sq256",
        len: 24576,
        packets: &[pkt(8192, 0), pkt(8192, 8192), pkt(8192, 16384)],
        adler: Some(&[0xdff65779, 0x77be784f, 0x8baf62bc]),
    },
    Captured {
        name: "hqx256",
        len: 49152,
        packets: &[pkt(16384, 0), pkt(16384, 16384), pkt(16384, 32768)],
        adler: Some(&[0x5f7d94d4, 0x441b8b35, 0x07237cdf]),
    },
    Captured {
        name: "444256",
        len: 86016,
        packets: &[pkt(28672, 0), pkt(28672, 28672), pkt(28672, 57344)],
        adler: Some(&[0x4af73bdf, 0x05df5efe, 0x6c594600]),
    },
    Captured {
        name: "std1080_trunc",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0x79e723d6]),
    },
    Captured {
        name: "std720_trunc",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0xc3112798]),
    },
    Captured {
        name: "ilace1080_trunc",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0x99d6234f]),
    },
    Captured {
        name: "std444_trunc",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0x816223da]),
    },
    Captured {
        name: "unkcid",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0x320c2323]),
    },
    Captured {
        name: "cid0",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0xcee822ed]),
    },
    Captured {
        name: "badoff",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0x194a08b5]),
    },
    Captured {
        name: "off29c",
        len: 512,
        packets: &[pkt(512, 0)],
        adler: Some(&[0x4ef908d0]),
    },
    Captured {
        name: "nohdr",
        len: 100,
        packets: &[pkt(100, 0)],
        adler: Some(&[0x1a474268]),
    },
    Captured {
        name: "hdronly",
        len: 106,
        packets: &[pkt(106, 0)],
        adler: Some(&[0xaa5542ee]),
    },
];

// ---------------------------------------------------------------------------
// Derived fixtures (built from the embedded ones)
// ---------------------------------------------------------------------------

/// 100 garbage bytes + the first HQ frame: the leading garbage is included
/// in the emitted packet (ffprobe-verified: one 16484-byte packet).
fn garbage_fixture() -> Vec<u8> {
    let hq = fixture("hq256");
    let mut v = vec![0xAAu8; 100];
    v.extend_from_slice(&hq[..16384]);
    v
}

/// HQ stream + 50 trailing garbage bytes: 3 frames + one 50-byte packet.
fn trail_fixture() -> Vec<u8> {
    let hq = fixture("hq256");
    let mut v = hq.clone();
    v.extend_from_slice(&[0xBBu8; 50]);
    v
}

/// First 1000 bytes of the HQ stream (truncated frame).
fn trunchr_fixture() -> Vec<u8> {
    fixture("hq256")[..1000].to_vec()
}

/// Real header + zero payload to the exact CID frame size.
fn zero_pad_fixture(name: &str, frame_size: usize) -> Vec<u8> {
    let hdr = fixture(name);
    let mut v = vec![0u8; frame_size];
    v[..hdr.len()].copy_from_slice(&hdr);
    v
}

// ---------------------------------------------------------------------------
// Our parser drivers
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ParsedPkt {
    data: Vec<u8>,
    key_frame: i32,
}

/// Whole buffer through the real `av_parser_parse2` entry point + EOF.
/// One call emits at most one frame, so loop over the returned index.
fn parse_whole(data: &[u8]) -> Vec<ParsedPkt> {
    let mut reg = ParserRegistry::new();
    reg.register(ff_dnxhd_parser());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXHD).expect("dnxhd parser");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_DNXHD;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    let mut out = Vec::new();
    let mut cpos = 0usize;
    let mut guard = 0usize;
    loop {
        guard += 1;
        assert!(guard < 1000, "parse loop did not converge");
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data[cpos..], 0, 0, cpos as i64)
            .expect("parse2");
        let has_pkt = pkt.is_some();
        if let Some(p) = pkt {
            out.push(ParsedPkt {
                data: p.data().to_vec(),
                key_frame: s.key_frame,
            });
        }
        if index > 0 {
            cpos += index as usize;
        } else if !has_pkt {
            break;
        }
        if cpos >= data.len() {
            break;
        }
    }
    // EOF flush.
    for _ in 0..4 {
        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, data.len() as i64).expect("parse2");
        let has_pkt = pkt.is_some();
        if let Some(p) = pkt {
            out.push(ParsedPkt {
                data: p.data().to_vec(),
                key_frame: s.key_frame,
            });
        }
        if index > 0 || !has_pkt {
            break;
        }
    }
    out
}

/// Direct `dnxhd_find_frame_end` driver: feeds `data` in `chunk`-sized
/// pieces, re-feeding the remainder past a returned frame end (exactly
/// what `av_parser_parse2`'s index return does), plus the EOF flush.
fn parse_chunked(data: &[u8], chunk: usize) -> Vec<ParsedPkt> {
    let mut dctx = DnxhdParser::new();
    let mut out = Vec::new();
    let mut buf: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let end = (pos + chunk.max(1)).min(data.len());
        let next = dnxhd_find_frame_end(&mut dctx, &data[pos..end]);
        if next == rustmpeg_codec_core::parser::END_NOT_FOUND {
            buf.extend_from_slice(&data[pos..end]);
            pos = end;
        } else {
            let n = next as usize;
            let mut frame = std::mem::take(&mut buf);
            frame.extend_from_slice(&data[pos..pos + n]);
            out.push(ParsedPkt { data: frame, key_frame: -1 });
            pos += n;
        }
    }
    if !buf.is_empty() {
        out.push(ParsedPkt { data: buf, key_frame: -1 });
    }
    out
}

/// Compare a parsed packet list against the captured C oracle.
fn check_against_captured(c: &Captured, got: &[ParsedPkt], ctx: &str) {
    let sizes: Vec<usize> = got.iter().map(|p| p.data.len()).collect();
    let want_sizes: Vec<usize> = c.packets.iter().map(|p| p.size).collect();
    assert_eq!(sizes, want_sizes, "{} sizes ({ctx})", c.name);
    let mut pos = 0usize;
    for (p, want) in got.iter().zip(c.packets.iter()) {
        assert_eq!(pos, want.pos, "{} pos ({ctx})", c.name);
        // The raw demuxer flags key iff key_frame is nonzero (C truthiness).
        assert_eq!(p.key_frame != 0, want.key, "{} key ({ctx})", c.name);
        pos += p.data.len();
    }
    if let Some(adler) = c.adler {
        assert_eq!(got.len(), adler.len(), "{} adler count ({ctx})", c.name);
        for (p, &want) in got.iter().zip(adler.iter()) {
            assert_eq!(
                av_adler32_update(0, &p.data),
                want,
                "{} adler32 ({ctx})",
                c.name
            );
        }
    }
}

/// Derived-fixture oracles (`const` so the slices are `'static`).
const GARBAGE_PKTS: &[Pkt] = &[pkt(16484, 0)];
const GARBAGE_ADLER: &[u32] = &[0x22875053];
const TRAIL_PKTS: &[Pkt] = &[
    pkt(16384, 0),
    pkt(16384, 16384),
    pkt(16384, 32768),
    pkt(50, 49152),
];
const TRAIL_ADLER: &[u32] = &[0x0f2b0deb, 0x879ae4a4, 0xb89a0287, 0xa3862486];
const TRUNCHR_PKTS: &[Pkt] = &[pkt(1000, 0)];
const TRUNCHR_ADLER: &[u32] = &[0xd2c8dfc6];
const Z1080_PKTS: &[Pkt] = &[pkt(188416, 0)];
const Z1080_ADLER: &[u32] = &[0x138123d6];
const Z720_PKTS: &[Pkt] = &[pkt(303104, 0)];
const Z720_ADLER: &[u32] = &[0x49e62798];
const ZIL_PKTS: &[Pkt] = &[pkt(606208, 0)];
const ZIL_ADLER: &[u32] = &[0xdbdf234f];

/// All fixtures (embedded + derived) with their captured oracle.
fn all_cases() -> Vec<(Captured, Vec<u8>)> {
    let mut cases = Vec::new();
    for c in CAPTURED {
        cases.push((*c, fixture(c.name)));
    }
    // Derived fixtures.
    let garbage = garbage_fixture();
    cases.push((
        Captured {
            name: "garbage",
            len: garbage.len(),
            packets: GARBAGE_PKTS,
            adler: Some(GARBAGE_ADLER),
        },
        garbage,
    ));
    let trail = trail_fixture();
    cases.push((
        Captured {
            name: "trail",
            len: trail.len(),
            packets: TRAIL_PKTS,
            adler: Some(TRAIL_ADLER),
        },
        trail,
    ));
    let trunchr = trunchr_fixture();
    cases.push((
        Captured {
            name: "trunchr",
            len: trunchr.len(),
            packets: TRUNCHR_PKTS,
            adler: Some(TRUNCHR_ADLER),
        },
        trunchr,
    ));
    let z1080 = zero_pad_fixture("std1080_trunc", 188416);
    cases.push((
        Captured {
            name: "std1080_zero",
            len: z1080.len(),
            packets: Z1080_PKTS,
            adler: Some(Z1080_ADLER),
        },
        z1080,
    ));
    let z720 = zero_pad_fixture("std720_trunc", 303104);
    cases.push((
        Captured {
            name: "std720_zero",
            len: z720.len(),
            packets: Z720_PKTS,
            adler: Some(Z720_ADLER),
        },
        z720,
    ));
    let zil = zero_pad_fixture("ilace1080_trunc", 606208);
    cases.push((
        Captured {
            name: "ilace1080_zero",
            len: zil.len(),
            packets: ZIL_PKTS,
            adler: Some(ZIL_ADLER),
        },
        zil,
    ));
    cases
}

// ---------------------------------------------------------------------------
// Captured-oracle tests (run without any external tool)
// ---------------------------------------------------------------------------

#[test]
fn captured_oracle_packetization() {
    for (c, data) in all_cases() {
        assert_eq!(data.len(), c.len, "{} fixture length", c.name);
        // Whole buffer through the real framework.
        let got = parse_whole(&data);
        check_against_captured(&c, &got, "whole");
        // Chunked sweep through the direct driver (chunk-independent).
        for chunk in [1usize, 2, 3, 7, 13, 64, 1000] {
            let got = parse_chunked(&data, chunk);
            check_against_captured(&c, &got, &format!("chunk {chunk}"));
        }
    }
}

#[test]
fn captured_oracle_packet_bytes() {
    // Every packet must be an exact slice of the input stream.
    for (c, data) in all_cases() {
        let got = parse_whole(&data);
        let mut off = 0usize;
        for p in &got {
            assert_eq!(
                p.data,
                data[off..off + p.data.len()],
                "{} slice",
                c.name
            );
            off += p.data.len();
        }
        assert_eq!(off, data.len(), "{} total", c.name);
    }
}

// ---------------------------------------------------------------------------
// Direct helper tests (full paths, no framework)
// ---------------------------------------------------------------------------

#[test]
fn helper_header_prefix() {
    use rustmpeg_codecs_video::dnxhd_parser::DNXHD_HEADER_INITIAL as HI;
    use rustmpeg_codecs_video::dnxhd_parser::DNXHD_HEADER_444 as H4;
    assert_eq!(ff_dnxhd_check_header_prefix(HI), HI);
    assert_eq!(ff_dnxhd_check_header_prefix(H4), H4);
    assert_eq!(ff_dnxhd_check_header_prefix(0), 0);
    // DNxHR: data_offset 0x0280, byte 4 = 0x03.
    assert_eq!(ff_dnxhd_check_header_prefix_hr(0x0000_0280_0300), 0x0000_0280_0300);
    assert_eq!(ff_dnxhd_check_header_prefix_hr(0x0000_0280_0100), 0);
    assert_eq!(ff_dnxhd_check_header_prefix_hr(0x0000_0281_0300), 0);
    assert_eq!(ff_dnxhd_check_header_prefix_hr(0x0000_2170_0300), 0x0000_2170_0300);
    assert_eq!(ff_dnxhd_check_header_prefix_hr(0x0000_2174_0300), 0);
    // parse_header_prefix: AV_RB32(buf) << 16 | buf[4] << 8.
    assert_eq!(
        ff_dnxhd_parse_header_prefix(&[0, 0, 2, 0x80, 1, 0]),
        HI
    );
    assert_eq!(
        ff_dnxhd_parse_header_prefix(&[0, 0, 2, 0x80, 2, 0]),
        H4
    );
    assert_eq!(
        ff_dnxhd_parse_header_prefix(&[0, 0, 2, 0x80, 3, 1]),
        0x0000_0280_0300
    );
}

#[test]
fn helper_frame_sizes() {
    // Fixed CIDs (generated table).
    assert_eq!(ff_dnxhd_get_frame_size(1235), 917504);
    assert_eq!(ff_dnxhd_get_frame_size(1237), 606208);
    assert_eq!(ff_dnxhd_get_frame_size(1253), 188416);
    assert_eq!(ff_dnxhd_get_frame_size(1256), 1835008);
    assert_eq!(ff_dnxhd_get_frame_size(1242), 606208);
    // DNxHR CIDs are variable-size (0).
    for cid in 1270..=1274 {
        assert_eq!(ff_dnxhd_get_frame_size(cid), 0);
    }
    assert_eq!(ff_dnxhd_get_frame_size(9999), -1);
    // HR frame sizes: 1920x1080 coincides with the fixed profile CIDs.
    assert_eq!(ff_dnxhd_get_hr_frame_size(1270, 1920, 1080), 1835008);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1271, 1920, 1080), 917504);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1272, 1920, 1080), 917504);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1273, 1920, 1080), 606208);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1274, 1920, 1080), 188416);
    // 256x120 real-encode sizes (ffprobe-verified).
    assert_eq!(ff_dnxhd_get_hr_frame_size(1270, 256, 120), 28672);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1271, 256, 120), 16384);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1272, 256, 120), 16384);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1273, 256, 120), 8192);
    assert_eq!(ff_dnxhd_get_hr_frame_size(1274, 256, 120), 8192);
    assert_eq!(ff_dnxhd_get_hr_frame_size(9999, 1920, 1080), -1);
    // Minimum clamp.
    assert_eq!(ff_dnxhd_get_hr_frame_size(1274, 16, 16), 8192);
}

#[test]
fn helper_descriptor() {
    let p = ff_dnxhd_parser();
    assert_eq!(p.name, "dnxhd");
    assert!(p.handles(AV_CODEC_ID_DNXHD));
    assert_eq!(
        p.codec_ids,
        [AV_CODEC_ID_DNXHD, 0, 0, 0, 0, 0, 0],
        "PARSER_CODEC_LIST zero-pads with AV_CODEC_ID_NONE"
    );
}

#[test]
fn helper_pict_type_constant() {
    // The dnxhd parser never sets pict_type; av_parser_init leaves it at
    // AV_PICTURE_TYPE_I (1). Guard the constant used by the oracle.
    assert_eq!(PT_I, 1);
    let mut reg = ParserRegistry::new();
    reg.register(ff_dnxhd_parser());
    let s: AVCodecParserContext = av_parser_init(&reg, AV_CODEC_ID_DNXHD).expect("parser");
    assert_eq!(s.pict_type, PT_I);
    assert_eq!(s.key_frame, -1);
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
        "rustmpeg_dnxhd_parser_{}_{}",
        std::process::id(),
        tag
    ));
    std::fs::create_dir_all(&d).expect("create temp dir");
    d
}

/// `ffprobe -f dnxhd -show_packets -show_entries packet=size,pos,flags
/// -of csv=p=0` -> (size, pos, key).
fn ffprobe_packets(ffprobe: &OsString, path: &PathBuf) -> Vec<(usize, usize, bool)> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-f",
            "dnxhd",
            "-show_packets",
            "-show_entries",
            "packet=size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut packets = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 3, "ffprobe csv: {line}");
        packets.push((
            cols[0].parse::<usize>().unwrap(),
            cols[1].parse::<usize>().unwrap(),
            cols[2].contains('K'),
        ));
    }
    packets
}

/// `ffmpeg -f dnxhd -i .. -c copy -f framecrc -` -> per-packet Adler-32.
fn ffmpeg_framecrc(ffmpeg: &OsString, path: &PathBuf) -> Vec<u32> {
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-f", "dnxhd", "-i"])
        .arg(path)
        .args(["-c", "copy", "-f", "framecrc", "-"])
        .output()
        .expect("spawn ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg framecrc {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut adlers = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // stream_index, dts, pts, duration, size, 0xCRC
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 6, "framecrc line: {line}");
        let crc = cols[5].trim();
        let crc = crc.strip_prefix("0x").unwrap_or(crc);
        adlers.push(u32::from_str_radix(crc, 16).unwrap());
    }
    adlers
}

#[test]
fn oracle_ffprobe_packetization() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("skipping oracle_ffprobe_packetization: system ffprobe not found");
        return;
    };
    let dir = temp_dir("ffprobe");
    for (c, data) in all_cases() {
        let path = dir.join(format!("{}.es", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let want = ffprobe_packets(&ffprobe, &path);
        assert_eq!(want.len(), c.packets.len(), "{} live packet count", c.name);
        for (got, exp) in want.iter().zip(c.packets.iter()) {
            assert_eq!(got.0, exp.size, "{} live size", c.name);
            assert_eq!(got.1, exp.pos, "{} live pos", c.name);
            assert_eq!(got.2, exp.key, "{} live key", c.name);
        }
        // Our parser (whole buffer) must match the live oracle too.
        let got = parse_whole(&data);
        let sizes: Vec<usize> = got.iter().map(|p| p.data.len()).collect();
        let want_sizes: Vec<usize> = want.iter().map(|p| p.0).collect();
        assert_eq!(sizes, want_sizes, "{} ours vs live", c.name);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oracle_ffmpeg_framecrc() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skipping oracle_ffmpeg_framecrc: system ffmpeg not found");
        return;
    };
    let dir = temp_dir("framecrc");
    for (c, data) in all_cases() {
        let Some(want) = c.adler else {
            continue;
        };
        let path = dir.join(format!("{}.es", c.name));
        std::fs::write(&path, &data).expect("write fixture");
        let live = ffmpeg_framecrc(&ffmpeg, &path);
        assert_eq!(live.len(), want.len(), "{} live adler count", c.name);
        for (got, exp) in live.iter().zip(want.iter()) {
            assert_eq!(got, exp, "{} live adler", c.name);
        }
        // Our parser's packets must hash to the same Adler-32.
        let got = parse_whole(&data);
        assert_eq!(got.len(), want.len(), "{} ours adler count", c.name);
        for (p, exp) in got.iter().zip(want.iter()) {
            assert_eq!(
                av_adler32_update(0, &p.data),
                *exp,
                "{} ours adler",
                c.name
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
