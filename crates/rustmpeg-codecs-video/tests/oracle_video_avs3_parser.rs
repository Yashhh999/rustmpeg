//! Oracle tests for the AVS3-P2/IEEE1857.10 parser
//! (`libavcodec/avs3_parser.c`, FFmpeg release/9.1).
//!
//! # Oracles
//!
//! 1. **Embedded ffprobe 9.1 oracle.** FFmpeg has no AVS3 *encoder*, so the
//!    fixtures are crafted elementary streams built from the IEEE1857.10
//!    start-code layout (`00 00 01 B0` sequence header, `00 00 01 B3` intra
//!    picture, `00 00 01 B6` inter picture, plus the `B1`/`B2` non-boundary
//!    units and edge cases). For each fixture the packet list
//!    `(size, position, key flag)` and the parser's own debug line
//!    (`AVS3 parse seq HDR: profile P; coded size: WxH; frame rate code: R`)
//!    were captured from the real FFmpeg 9.1 build:
//!
//!    ```text
//!    ffprobe -hide_banner -loglevel debug -f avs3 \
//!            -show_packets -show_entries packet=size,pos,flags -of csv=p=0 X.avs3
//!    ```
//!
//!    and are embedded below as hex + tables.
//! 2. **Live ffprobe 9.1.** [`system_oracle`] walks `PATH` for `ffprobe`,
//!    skipping any binary whose `-version` mentions `rustmpeg` (the workspace
//!    CLI can shadow the system one) and any non-9.1 build. When found, every
//!    fixture is re-checked against it at test time; when absent the embedded
//!    oracle still applies (the test prints a skip note).
//! 3. **Known-answer metadata tests.** The sequence-header bit reads
//!    (profile / sample precision / rate code / low delay) and the picture
//!    header reads (key frame / picture type) are checked against values
//!    traced from the C source, including the upstream MAIN10 off-by-3 quirk
//!    (see `avs3_parser` module docs).
//!
//! # Harness
//!
//! The parser is driven through the shared `av_parser_parse2` framework
//! (`rustmpeg-codec-core`), exactly like libavformat's `parse_packet()`:
//! data is fed in chunks, a call that consumes nothing is retried with the
//! same data, and the parser is flushed with an empty buffer at EOF. Every
//! fixture is checked with many chunk sizes (whole buffer, 1, 2, 3, 7, 64,
//! 100, 512, 4096 and pseudo-random sizes); the packet sequence must be
//! chunk-invariant and match the oracle for all of them.
//!
//! # Key-flag formula
//!
//! libavformat marks a packet key when
//! `(s->key_frame == 1) || (s->key_frame == -1 && s->pict_type == AV_PICTURE_TYPE_I)`
//! (`demux.c` `parse_packet`). The harness reproduces this from the parser
//! context so the embedded/live ffprobe key flags are comparable.

// The fixture builder and the byte-position arithmetic mirror the C parser
// and the demuxer loop, so the cast lints are inherent here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::needless_raw_string_hashes,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::unreadable_literal
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVS3;
use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};
use rustmpeg_codecs_video::avs3_parser::{
    avs3_ispic, avs3_isunit, Avs3Parser, AVS3_PROFILE_BASELINE_MAIN,
    AVS3_PROFILE_BASELINE_MAIN10, FF_AVS3_FRAME_RATE_TAB,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE};
use rustmpeg_util::AVRational;

// ===========================================================================
// Fixtures (hex) + embedded ffprobe 9.1 oracle data
// ===========================================================================

/// `basic.avs3` (129 bytes), crafted AVS3 elementary stream.
const BASIC_HEX: &str = "000001b022008008000c12030000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b63c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

const BASIC_PKT: &[(usize, i64, bool)] = &[(45, 0, true), (28, 45, false), (28, 73, false), (28, 101, true)];
const BASIC_SEQ: &[(i32, i32)] = &[(34, 8)];

/// `main8.avs3` (125 bytes), crafted AVS3 elementary stream.
const MAIN8_HEX: &str = "000001b020008010001812050000000080000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b63c3c3c3c3f3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b63c3c3c3c3e3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c";

const MAIN8_PKT: &[(usize, i64, bool)] = &[(53, 0, true), (36, 53, false), (36, 89, false)];
const MAIN8_SEQ: &[(i32, i32)] = &[(32, 5)];

/// `main10.avs3` (57 bytes), crafted AVS3 elementary stream.
const MAIN10_HEX: &str = "000001b0220080f0010e14100000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c";

const MAIN10_PKT: &[(usize, i64, bool)] = &[(37, 0, true), (20, 37, false)];
const MAIN10_SEQ: &[(i32, i32)] = &[(34, 0)];

/// `single.avs3` (33 bytes), crafted AVS3 elementary stream.
const SINGLE_HEX: &str = "000001b022008008000c12040000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a";

const SINGLE_PKT: &[(usize, i64, bool)] = &[(33, 0, true)];
const SINGLE_SEQ: &[(i32, i32)] = &[(34, 0)];

/// `userdata.avs3` (81 bytes), crafted AVS3 elementary stream.
const USERDATA_HEX: &str = "000001b022008008000c12030000000000000001b27777777777777777000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b1000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c";

const USERDATA_PKT: &[(usize, i64, bool)] = &[(57, 0, true), (24, 57, false)];
const USERDATA_SEQ: &[(i32, i32)] = &[(34, 8)];

/// `noseq.avs3` (84 bytes), crafted AVS3 elementary stream.
const NOSEQ_HEX: &str = "000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

const NOSEQ_PKT: &[(usize, i64, bool)] = &[(28, 0, true), (28, 28, false), (28, 56, true)];
const NOSEQ_SEQ: &[(i32, i32)] = &[];

/// `twoseq.avs3` (118 bytes), crafted AVS3 elementary stream.
const TWOSEQ_HEX: &str = "000001b022008008000c12030000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b022008004000612060000000000000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

const TWOSEQ_PKT: &[(usize, i64, bool)] = &[(45, 0, true), (45, 45, true), (28, 90, true)];
const TWOSEQ_SEQ: &[(i32, i32)] = &[(34, 8), (34, 0)];

/// `strayb3.avs3` (73 bytes), crafted AVS3 elementary stream.
const STRAYB3_HEX: &str = "000001b022b38008000c12030000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c";

const STRAYB3_PKT: &[(usize, i64, bool)] = &[(17, 0, true), (28, 17, true), (28, 45, false)];
const STRAYB3_SEQ: &[(i32, i32)] = &[(34, 8)];

/// `shortinter.avs3` (74 bytes), crafted AVS3 elementary stream.
const SHORTINTER_HEX: &str = "000001b022008008000c12030000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001b63c3c3c3c3c000001b63c3c3c3c3c3c000001b63d3d3d3d3d3d";

const SHORTINTER_PKT: &[(usize, i64, bool)] = &[(45, 0, true), (9, 45, false), (10, 54, false), (10, 64, false)];
const SHORTINTER_SEQ: &[(i32, i32)] = &[(34, 8)];

/// `tiny.avs3` (5 bytes), crafted AVS3 elementary stream.
const TINY_HEX: &str = "000001b022";

const TINY_PKT: &[(usize, i64, bool)] = &[(5, 0, true)];
const TINY_SEQ: &[(i32, i32)] = &[(34, 0)];

/// `prefix4.avs3` (4 bytes), crafted AVS3 elementary stream.
const PREFIX4_HEX: &str = "000001b0";

const PREFIX4_PKT: &[(usize, i64, bool)] = &[(4, 0, true)];
const PREFIX4_SEQ: &[(i32, i32)] = &[];

/// `b1only.avs3` (32 bytes), crafted AVS3 elementary stream.
const B1ONLY_HEX: &str = "000001b1000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

const B1ONLY_PKT: &[(usize, i64, bool)] = &[(32, 0, true)];
const B1ONLY_SEQ: &[(i32, i32)] = &[];

/// `interfirst.avs3` (56 bytes), crafted AVS3 elementary stream.
const INTERFIRST_HEX: &str = "000001b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

const INTERFIRST_PKT: &[(usize, i64, bool)] = &[(28, 0, false), (28, 28, true)];
const INTERFIRST_SEQ: &[(i32, i32)] = &[];

// ===========================================================================
// Harness
// ===========================================================================

/// One emitted packet: payload bytes, size, byte position (C `frame_offset`)
/// and key flag.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Packet {
    data: Vec<u8>,
    size: usize,
    pos: i64,
    key: bool,
}

fn unhex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

/// Deterministic LCG chunking (same constants as the image/audio oracles).
struct Lcg(u64);
impl Lcg {
    fn next_chunk(&mut self, max: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize % max.max(1)) + 1
    }
}

struct Harness {
    s: rustmpeg_codec_core::parser::AVCodecParserContext,
    avctx: AVCodecContext,
}

impl Harness {
    fn new() -> Self {
        let mut reg = ParserRegistry::new();
        reg.register(Avs3Parser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_AVS3).expect("avs3 parser init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        Self { s, avctx }
    }

    /// One `av_parser_parse2` call. The key flag reproduces demux.c:
    /// `(key_frame == 1) || (key_frame == -1 && pict_type == I)`.
    fn call(&mut self, data: &[u8]) -> (i32, Option<Packet>) {
        let (index, pkt) =
            av_parser_parse2(&mut self.s, &mut self.avctx, data, 0, 0, 0).expect("avs3 parse");
        let p = pkt.map(|p| {
            let data = p.data().to_vec();
            let size = data.len();
            Packet {
                data,
                size,
                pos: self.s.frame_offset,
                key: self.s.key_frame == 1
                    || (self.s.key_frame == -1 && self.s.pict_type == picture_type::I),
            }
        });
        (index, p)
    }

    /// EOF flush: empty-buffer calls until no more packets.
    fn flush(&mut self, out: &mut Vec<Packet>) {
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000, "avs3 flush stalled");
            let (consumed, pkt) = self.call(&[]);
            let done = pkt.is_none() && consumed == 0;
            if let Some(p) = pkt {
                out.push(p);
            }
            if done {
                break;
            }
        }
    }

    /// Drive the parser over `data` in `chunk`-byte pieces (0 = whole buffer)
    /// plus the EOF flush. Returns the packet sequence and the final avctx.
    fn run(data: &[u8], chunk: usize, random: bool) -> (Vec<Packet>, AVCodecContext) {
        let mut h = Self::new();
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut lcg = Lcg(0x5eed_1234_abcd_0001);
        while pos < data.len() {
            let remaining = data.len() - pos;
            let n = if random {
                lcg.next_chunk(9000)
            } else {
                chunk
            };
            let n = n.max(1).min(remaining);
            let slice = &data[pos..pos + n];
            let mut retries = 0;
            loop {
                let (consumed, pkt) = h.call(slice);
                let got_pkt = pkt.is_some();
                if let Some(p) = pkt {
                    out.push(p);
                }
                if consumed > 0 {
                    assert!(
                        consumed as usize <= slice.len(),
                        "consumed {consumed} > {}",
                        slice.len()
                    );
                    pos += consumed as usize;
                    break;
                }
                // consumed == 0: a packet was emitted (parser state advanced,
                // retry the same slice) — avs3_parse never returns 0 with no
                // output for non-empty input (it returns buf_size while
                // buffering), so this branch is only the retry path.
                assert!(got_pkt, "avs3 parse made no progress on non-empty input");
                retries += 1;
                assert!(retries < 8, "avs3 parser keeps consuming nothing");
            }
        }
        h.flush(&mut out);
        (out, h.avctx)
    }
}

/// A fixture + its embedded ffprobe 9.1 oracle.
struct Fixture {
    name: &'static str,
    hex: &'static str,
    pkt: &'static [(usize, i64, bool)],
    /// (profile, ratecode) pairs from the parser debug log, in order.
    seq: &'static [(i32, i32)],
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "basic", hex: BASIC_HEX, pkt: BASIC_PKT, seq: BASIC_SEQ },
    Fixture { name: "main8", hex: MAIN8_HEX, pkt: MAIN8_PKT, seq: MAIN8_SEQ },
    Fixture { name: "main10", hex: MAIN10_HEX, pkt: MAIN10_PKT, seq: MAIN10_SEQ },
    Fixture { name: "single", hex: SINGLE_HEX, pkt: SINGLE_PKT, seq: SINGLE_SEQ },
    Fixture { name: "userdata", hex: USERDATA_HEX, pkt: USERDATA_PKT, seq: USERDATA_SEQ },
    Fixture { name: "noseq", hex: NOSEQ_HEX, pkt: NOSEQ_PKT, seq: NOSEQ_SEQ },
    Fixture { name: "twoseq", hex: TWOSEQ_HEX, pkt: TWOSEQ_PKT, seq: TWOSEQ_SEQ },
    Fixture { name: "strayb3", hex: STRAYB3_HEX, pkt: STRAYB3_PKT, seq: STRAYB3_SEQ },
    Fixture { name: "shortinter", hex: SHORTINTER_HEX, pkt: SHORTINTER_PKT, seq: SHORTINTER_SEQ },
    Fixture { name: "tiny", hex: TINY_HEX, pkt: TINY_PKT, seq: TINY_SEQ },
    Fixture { name: "prefix4", hex: PREFIX4_HEX, pkt: PREFIX4_PKT, seq: PREFIX4_SEQ },
    Fixture { name: "b1only", hex: B1ONLY_HEX, pkt: B1ONLY_PKT, seq: B1ONLY_SEQ },
    Fixture { name: "interfirst", hex: INTERFIRST_HEX, pkt: INTERFIRST_PKT, seq: INTERFIRST_SEQ },
];

fn packets_of(got: &[Packet]) -> Vec<(usize, i64, bool)> {
    got.iter().map(|p| (p.size, p.pos, p.key)).collect()
}

// ===========================================================================
// Real ffprobe / ffmpeg 9.1
// ===========================================================================

fn version_output(bin: &Path) -> Option<String> {
    Command::new(bin)
        .arg("-version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// True when a `-version` transcript belongs to the workspace's own CLI
/// rather than a real FFmpeg build.
fn is_rustmpeg(version: &str) -> bool {
    version.to_ascii_lowercase().contains("rustmpeg")
}

/// Walk `PATH` for `name` (e.g. `ffprobe`), skipping `target/` directories
/// and any binary whose `-version` mentions `rustmpeg`.
fn system_oracle(name: &str) -> Option<(PathBuf, String)> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe.as_str());
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            continue;
        }
        if let Some(v) = version_output(&cand) {
            if !is_rustmpeg(&v) {
                return Some((cand, v));
            }
        }
    }
    None
}

/// Parse the parser's debug line
/// `AVS3 parse seq HDR: profile P; coded size: WxH; frame rate code: R`.
fn parse_seq_log(line: &str) -> Option<(i32, i32, i32, i32)> {
    let rest = line.split("AVS3 parse seq HDR: profile ").nth(1)?;
    let profile = rest.split(';').next()?.trim().parse().ok()?;
    let rest = rest.split("coded size: ").nth(1)?;
    let (w, rest) = rest.split_once('x')?;
    let w: i32 = w.trim().parse().ok()?;
    let h = rest.split(';').next()?.trim().parse().ok()?;
    let rest = rest.split("frame rate code: ").nth(1)?;
    let ratecode = rest.trim().parse().ok()?;
    Some((profile, w, h, ratecode))
}

/// Run the live ffprobe 9.1 oracle on `data`. Returns the packet list and
/// the `(profile, ratecode)` sequence, or `None` when no 9.1 ffprobe is on
/// PATH.
fn live_ffprobe(data: &[u8], name: &str) -> Option<(Vec<(usize, i64, bool)>, Vec<(i32, i32)>)> {
    let (ffprobe, version) = system_oracle("ffprobe")?;
    if !version.contains("9.1") {
        eprintln!("avs3 oracle: ffprobe is not 9.1 ({version}), skipping live check");
        return None;
    }
    let path = std::env::temp_dir().join(format!(
        "rustmpeg_avs3_oracle_{name}_{}.avs3",
        std::process::id()
    ));
    let wrote = std::fs::write(&path, data);
    if wrote.is_err() {
        eprintln!("avs3 oracle: cannot write {}: {:?}", path.display(), wrote.err());
        return None;
    }
    let out = Command::new(&ffprobe)
        .args([
            "-hide_banner",
            "-loglevel",
            "debug",
            "-f",
            "avs3",
            "-show_packets",
            "-show_entries",
            "packet=size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            eprintln!("avs3 oracle: ffprobe failed: {e}");
            return None;
        }
    };
    let mut pk = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let line = line.trim();
        let Some((size, rest)) = line.split_once(',') else { continue };
        let Some((pos, flags)) = rest.split_once(',') else { continue };
        let (Ok(size), Ok(pos)) = (size.parse::<usize>(), pos.parse::<i64>()) else {
            continue;
        };
        pk.push((size, pos, flags.starts_with('K')));
    }
    let mut seq = Vec::new();
    for line in String::from_utf8_lossy(&out.stderr).lines() {
        if let Some((profile, _w, _h, ratecode)) = parse_seq_log(line) {
            seq.push((profile, ratecode));
        }
    }
    Some((pk, seq))
}

// ===========================================================================
// Tests
// ===========================================================================

/// Every fixture, every chunk size: the packet sequence is chunk-invariant
/// and matches the embedded ffprobe 9.1 oracle byte-for-byte.
#[test]
fn fixtures_match_embedded_oracle() {
    for fx in FIXTURES {
        let data = unhex(fx.hex);
        // The oracle packets tile the raw stream exactly.
        let total: usize = fx.pkt.iter().map(|p| p.0).sum();
        assert_eq!(total, data.len(), "{}: oracle sizes do not cover the stream", fx.name);
        let want: Vec<(usize, i64, bool)> = fx.pkt.to_vec();
        for &chunk in &[0usize, 1, 2, 3, 7, 64, 100, 512, 4096, 65536] {
            for &random in &[false, true] {
                let (got, _avctx) = Harness::run(&data, chunk, random);
                assert_eq!(
                    packets_of(&got),
                    want,
                    "{}: packet (size,pos,key) mismatch (chunk={chunk}, random={random})",
                    fx.name
                );
                // The emitted packet bytes must be exactly the corresponding
                // stream slice (byte-for-byte, not just the length).
                let mut off = 0usize;
                for (i, p) in got.iter().enumerate() {
                    let n = want[i].0;
                    assert_eq!(p.size, n, "{}: packet {i} size", fx.name);
                    assert_eq!(
                        p.data,
                        data[off..off + n],
                        "{}: packet {i} bytes",
                        fx.name
                    );
                    off += n;
                }
                assert_eq!(off, data.len(), "{}: all bytes accounted for", fx.name);
            }
        }
        println!(
            "{}: {} packets chunk-invariant, {} bytes, seqlog {:?}",
            fx.name,
            fx.pkt.len(),
            data.len(),
            fx.seq
        );
    }
}

/// Live differential against the real FFmpeg 9.1 ffprobe (walk PATH, skip
/// rustmpeg binaries). Skipped when no 9.1 ffprobe is available.
#[test]
fn fixtures_match_live_ffprobe() {
    let (_ffprobe, version) = match system_oracle("ffprobe") {
        Some(v) => v,
        None => {
            eprintln!("avs3 oracle: no ffprobe on PATH, skipping live differential");
            return;
        }
    };
    if !version.contains("9.1") {
        eprintln!("avs3 oracle: ffprobe is not 9.1 ({version}), skipping live differential");
        return;
    }
    eprintln!("avs3 oracle: ffprobe {}", version.lines().next().unwrap_or(""));
    for fx in FIXTURES {
        let data = unhex(fx.hex);
        let Some((want_pkt, want_seq)) = live_ffprobe(&data, fx.name) else {
            continue;
        };
        let (got, avctx) = Harness::run(&data, 0, false);
        assert_eq!(
            packets_of(&got),
            want_pkt,
            "{}: live ffprobe packet mismatch",
            fx.name
        );
        // The parser's rate code is observable through avctx.framerate
        // (framerate = FF_AVS3_FRAME_RATE_TAB[ratecode]). Compare the last
        // sequence header's rate code: embedded oracle vs live debug log, and
        // the final avctx.framerate against the table entry.
        if let (Some((&(_, emb_rc), _)), Some((&(_, live_rc), _))) =
            (fx.seq.split_last(), want_seq.split_last())
        {
            assert_eq!(emb_rc, live_rc, "{}: embedded vs live ratecode", fx.name);
            assert_eq!(
                avctx.framerate(),
                FF_AVS3_FRAME_RATE_TAB[emb_rc as usize],
                "{}: final framerate vs ratecode {}",
                fx.name,
                emb_rc
            );
        }
        println!(
            "{}: live ffprobe 9.1 match ({} packets, {} seq headers)",
            fx.name,
            want_pkt.len(),
            want_seq.len()
        );
    }
}

/// Sequence-header metadata through the full `av_parser_parse2` framework,
/// with the C parser's exact bit positions (including the MAIN10 off-by-3
/// quirk). The payload is built at the *parser's* bit layout, so the values
/// below are what the C code reads.
fn seq_payload(profile: u8, sample_precision: u32, ratecode: u32, low_delay: u32) -> Vec<u8> {
    let mut bits: Vec<u8> = Vec::new();
    let mut push = |val: u32, n: u32| {
        for i in (0..n).rev() {
            // `val` is a u32: bit positions >= 32 are zero (the 47-bit skip
            // field is wider than 32 bits).
            let bit = if i >= 32 { 0 } else { (val >> i) & 1 };
            bits.push(bit as u8);
        }
    };
    push(u32::from(profile), 8);
    push(0, 47); // level .. sample_precision (skipped by the parser)
    if profile == AVS3_PROFILE_BASELINE_MAIN10 {
        push(sample_precision, 3); // re-read: the upstream off-by-3 quirk
    }
    push(0, 5); // resv(1) aspect(4)
    push(ratecode, 4);
    push(0, 32); // bitrate
    push(low_delay, 1);
    while bits.len() % 8 != 0 {
        bits.push(0);
    }
    bits.chunks(8)
        .map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | b))
        .collect()
}

fn parse_seq_fixture(payload: &[u8]) -> (AVCodecContext, rustmpeg_codec_core::parser::AVCodecParserContext) {
    let mut reg = ParserRegistry::new();
    reg.register(Avs3Parser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_AVS3).expect("avs3 parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AVS3;
    avctx.set_width_height(320, 240);
    let mut buf = vec![0x00, 0x00, 0x01, 0xB0];
    buf.extend_from_slice(payload);
    let (_index, pkt) = av_parser_parse2(&mut s, &mut avctx, &buf, 0, 0, 0).expect("seq parse");
    assert!(pkt.is_none(), "seq header alone must not emit a packet");
    // The seq header is buffered (no picture boundary yet); flush it so the
    // NAL-unit analysis runs.
    let (_i2, p2) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).expect("seq flush");
    assert!(p2.is_some(), "seq header must flush as one frame");
    (avctx, s)
}

#[test]
fn metadata_main10_sample_precision() {
    // sample_precision 1 -> YUV420P, 2 -> YUV420P10LE, 0 -> NONE.
    for (sp, want) in [(1u32, AV_PIX_FMT_YUV420P), (2, AV_PIX_FMT_YUV420P10LE), (0, AV_PIX_FMT_NONE), (7, AV_PIX_FMT_NONE)] {
        let payload = seq_payload(AVS3_PROFILE_BASELINE_MAIN10, sp, 3, 0);
        let (avctx, s) = parse_seq_fixture(&payload);
        assert_eq!(avctx.pix_fmt(), want, "sample_precision {sp}");
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, picture_type::I);
        // ratecode 3 -> 25/1 (parser layout), low_delay 0 -> has_b_frames 1
        assert_eq!(avctx.framerate(), AVRational::new(25, 1));
        assert_eq!(avctx.has_b_frames(), 1);
        // width/height copied from avctx (320x240), not the bitstream
        assert_eq!(s.width, 320);
        assert_eq!(s.coded_width, 320);
        assert_eq!(s.height, 240);
        assert_eq!(s.coded_height, 240);
    }
}

#[test]
fn metadata_main_profile_and_low_delay() {
    // MAIN profile: pix_fmt untouched (still NONE), ratecode 5 -> 30/1,
    // low_delay 1 -> has_b_frames stays 0.
    let payload = seq_payload(AVS3_PROFILE_BASELINE_MAIN, 1, 5, 1);
    let (avctx, s) = parse_seq_fixture(&payload);
    assert_eq!(avctx.pix_fmt(), AV_PIX_FMT_NONE);
    assert_eq!(avctx.framerate(), AVRational::new(30, 1));
    assert_eq!(avctx.has_b_frames(), 0);
    assert_eq!(s.key_frame, 1);
    assert_eq!(s.pict_type, picture_type::I);

    // ratecode 1 -> 24000/1001, ratecode 13 -> 300/1, ratecode 0 -> 0/0.
    for (rc, want) in [(1u32, AVRational::new(24000, 1001)), (13, AVRational::new(300, 1)), (0, AVRational::new(0, 0)), (15, AVRational::new(0, 0))] {
        let payload = seq_payload(AVS3_PROFILE_BASELINE_MAIN, 1, rc, 1);
        let (avctx, _s) = parse_seq_fixture(&payload);
        assert_eq!(avctx.framerate(), want, "ratecode {rc}");
    }
}

#[test]
fn metadata_inter_picture_types() {
    // Inter picture: key_frame 0; buf[8] & 3 == 1|3 -> P, 0|2 -> B.
    let mut reg = ParserRegistry::new();
    reg.register(Avs3Parser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_AVS3).expect("avs3 parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AVS3;
    for (b8, want) in [(0x3Cu8, picture_type::B), (0x3D, picture_type::P), (0x3E, picture_type::B), (0x3F, picture_type::P)] {
        let mut buf = vec![0x00, 0x00, 0x01, 0xB6, 0x3C, 0x3C, 0x3C, 0x3C, b8, 0x3C];
        // make the frame end at the next picture so it is emitted
        buf.extend_from_slice(&[0x00, 0x00, 0x01, 0xB3, 0x5A]);
        let (_i, _p) = av_parser_parse2(&mut s, &mut avctx, &buf, 0, 0, 0).expect("inter parse");
        assert_eq!(s.key_frame, 0, "b8 {b8:#x}");
        assert_eq!(s.pict_type, want, "b8 {b8:#x}");
    }
}

#[test]
fn frame_rate_table_and_constants() {
    let want = [
        (0, 0), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1),
        (60000, 1001), (60, 1), (100, 1), (120, 1), (200, 1), (240, 1), (300, 1),
        (0, 0), (0, 0),
    ];
    for (i, (n, d)) in want.iter().enumerate() {
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[i], AVRational::new(*n, *d), "rate code {i}");
    }
    assert!(avs3_ispic(0xB3) && avs3_ispic(0xB6));
    assert!(!avs3_ispic(0xB0) && !avs3_ispic(0xB1) && !avs3_ispic(0xB2));
    assert!(avs3_isunit(0xB0) && avs3_isunit(0xB3) && avs3_isunit(0xB6));
    assert!(!avs3_isunit(0xB1) && !avs3_isunit(0xB2) && !avs3_isunit(0xB7));
}

#[test]
fn descriptor_covers_avs3_only() {
    let d = Avs3Parser::descriptor();
    assert_eq!(d.name, "avs3");
    assert!(d.handles(AV_CODEC_ID_AVS3));
    // The descriptor's codec_ids list is zero-padded with AV_CODEC_ID_NONE,
    // so handles(AV_CODEC_ID_NONE) is true by construction (av_parser_init
    // guards the NONE case separately). A different video codec must not match.
    assert!(!d.handles(rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVS2));
    assert!(!d.handles(rustmpeg_codec_core::codec_id::AV_CODEC_ID_CAVS));
}
