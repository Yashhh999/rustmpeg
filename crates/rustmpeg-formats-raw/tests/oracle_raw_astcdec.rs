//! Oracle tests for the ASTC demuxer (`libavformat/astcdec.c`, FFmpeg
//! release/9.1), ported into `rustmpeg-formats-raw` as the `astcdec` module.
//!
//! Fixtures are embedded as hex. The stream/packet expectations were captured
//! from the Gyan `ffprobe 9.1-full_build` (the same build the other
//! `oracle_raw_*` tests use). When an ffprobe binary is found on `PATH` (the
//! search skips any binary whose `-version` mentions "rustmpeg"),
//! `astc_ffprobe_parity` re-runs it live on every fixture and compares the
//! demuxer-owned fields.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * `pts`/`dts` interpolation and the video packet `duration` are produced
//!   by `compute_pkt_fields()` in libavformat/demux.c (ffprobe shows
//!   `pts=0 dts=0 duration=1` for the single image). The tests assert the
//!   demuxer leaves them at `AV_NOPTS_VALUE`/`AV_NOPTS_VALUE`/`0`.
//! * The `K` flag is set by the demuxer itself (`AV_PKT_FLAG_KEY`).
//! * `pos` is the payload start (16), recorded by `av_get_packet`.
//! * ffprobe stops its packet loop silently on a demuxer error, so the
//!   truncation fixtures still print the stream but no packets.
//!
//! Documented limits:
//! * `w256` (block 255x1) and `bz2` (block 4x4x2) are accepted by the
//!   demuxer (it only rejects zero block sizes and `dz != 1`), but ffprobe
//!   9.1 opens the libastcenc decoder during `avformat_find_stream_info`,
//!   which rejects those block sizes and aborts the run. They are therefore
//!   exercised against the demuxer only (`oracle: false`).
//! * The 24-bit little-endian geometry read is covered by the in-module unit
//!   tests (`astcdec.rs`), which construct headers directly.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ASTC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::astcdec::AstcDemuxer;
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag};

// ---------------------------------------------------------------------------
// Embedded fixtures (real ffprobe 9.1 oracle captured at dev time)
// ---------------------------------------------------------------------------

const BASIC_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const IMAGE_8X8_HEX: &str = "13 AB A1 5C 04 04 01 08 00 00 08 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69 6A 6B 6C 6D 6E 6F 70 71 72 73 74 75 76 77 78 79 7A 7B 7C 7D 7E 7F 80 81 82 83 84 85 86 87 88 89 8A 8B 8C 8D 8E 8F 90 91 92 93 94 95 96 97 98 99";
const BLOCK_5X4_HEX: &str = "13 AB A1 5C 05 04 01 0A 00 00 0A 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69 6A 6B 6C 6D 6E 6F 70 71 72 73 74 75 76 77 78 79 7A 7B 7C 7D 7E 7F 80 81 82 83 84 85 86 87 88 89 8A 8B 8C 8D 8E 8F 90 91 92 93 94 95 96 97 98 99 9A 9B 9C 9D 9E 9F A0 A1 A2 A3 A4 A5 A6 A7 A8 A9 AA AB AC AD AE AF B0 B1 B2 B3 B4 B5 B6 B7 B8 B9";
const BLOCK_6X6_HEX: &str = "13 AB A1 5C 06 06 01 0C 00 00 0C 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69 6A 6B 6C 6D 6E 6F 70 71 72 73 74 75 76 77 78 79 7A 7B 7C 7D 7E 7F 80 81 82 83 84 85 86 87 88 89 8A 8B 8C 8D 8E 8F 90 91 92 93 94 95 96 97 98 99";
const W256_HEX: &str = "13 AB A1 5C FF 01 01 00 01 00 01 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69 6A 6B 6C 6D 6E 6F 70 71 72 73 74 75 76 77 78 79";
const ONE_BY_ONE_HEX: &str = "13 AB A1 5C 04 04 01 01 00 00 01 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const BZ2_HEX: &str = "13 AB A1 5C 04 04 02 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const TRAILING_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69 01 02 03 04";
const TRUNC_PAYLOAD_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61";
const NO_PAYLOAD_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 04 00 00 01 00 00";
const BAD_MAGIC_HEX: &str = "00 AB A1 5C 04 04 01 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const ZERO_BLOCK_HEX: &str = "13 AB A1 5C 00 04 01 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const ZERO_BY_HEX: &str = "13 AB A1 5C 04 00 01 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const ZERO_BZ_HEX: &str = "13 AB A1 5C 04 04 00 04 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const ZERO_W_HEX: &str = "13 AB A1 5C 04 04 01 00 00 00 04 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const ZERO_H_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 00 00 00 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const DZ2_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 04 00 00 02 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const TOO_LARGE_HEX: &str = "13 AB A1 5C 01 01 01 FF FF FF FF FF FF 01 00 00 5A 5B 5C 5D 5E 5F 60 61 62 63 64 65 66 67 68 69";
const SHORT_HEADER_HEX: &str = "13 AB A1 5C 04 04 01 04";
const PROBE_SHORT_HEX: &str = "13 AB A1 5C 04 04 01 04 00 00 04 00 00 01 00";

/// Decode a whitespace-separated hex string.
fn decode_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(
            u8::from_str_radix(tok, 16)
                .unwrap_or_else(|e| panic!("bad hex token {tok:?}: {e}")),
        );
    }
    out
}

struct Fixture {
    name: &'static str,
    hex: &'static str,
    probe: i32,
    /// `read_header` error (`None` = success).
    header_error: Option<i32>,
    /// Stream geometry on success.
    width: i32,
    height: i32,
    /// `Some(n)` = one packet of `n` payload bytes at `pos == 16`;
    /// `None` = no packet (truncated image).
    packet_size: Option<usize>,
    /// Error after the packet(s).
    end: i32,
    /// Whether the live ffprobe oracle can compare this fixture.
    oracle: bool,
    /// Stable substring of the ffprobe stderr (the C `av_log` message).
    stderr_contains: Option<&'static str>,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "basic", hex: BASIC_HEX, probe: 100, header_error: None, width: 4, height: 4, packet_size: Some(16), end: AVERROR_EOF, oracle: true, stderr_contains: None },
    Fixture { name: "image_8x8", hex: IMAGE_8X8_HEX, probe: 100, header_error: None, width: 8, height: 8, packet_size: Some(64), end: AVERROR_EOF, oracle: true, stderr_contains: None },
    Fixture { name: "block_5x4", hex: BLOCK_5X4_HEX, probe: 100, header_error: None, width: 10, height: 10, packet_size: Some(96), end: AVERROR_EOF, oracle: true, stderr_contains: None },
    Fixture { name: "block_6x6", hex: BLOCK_6X6_HEX, probe: 100, header_error: None, width: 12, height: 12, packet_size: Some(64), end: AVERROR_EOF, oracle: true, stderr_contains: None },
    // Accepted by the demuxer; libastcenc rejects the block size in ffprobe.
    Fixture { name: "w256", hex: W256_HEX, probe: 100, header_error: None, width: 256, height: 1, packet_size: Some(32), end: AVERROR_EOF, oracle: false, stderr_contains: None },
    Fixture { name: "one_by_one", hex: ONE_BY_ONE_HEX, probe: 100, header_error: None, width: 1, height: 1, packet_size: Some(16), end: AVERROR_EOF, oracle: true, stderr_contains: None },
    Fixture { name: "bz2", hex: BZ2_HEX, probe: 100, header_error: None, width: 4, height: 4, packet_size: Some(16), end: AVERROR_EOF, oracle: false, stderr_contains: None },
    Fixture { name: "trailing", hex: TRAILING_HEX, probe: 100, header_error: None, width: 4, height: 4, packet_size: Some(16), end: AVERROR_EOF, oracle: true, stderr_contains: None },
    Fixture { name: "trunc_payload", hex: TRUNC_PAYLOAD_HEX, probe: 100, header_error: None, width: 4, height: 4, packet_size: None, end: AVERROR_INVALIDDATA, oracle: true, stderr_contains: Some("Truncated ASTC image: got 8 of 16 bytes.") },
    Fixture { name: "no_payload", hex: NO_PAYLOAD_HEX, probe: 100, header_error: None, width: 4, height: 4, packet_size: None, end: AVERROR_INVALIDDATA, oracle: true, stderr_contains: Some("Truncated ASTC image: got 0 of 16 bytes.") },
    Fixture { name: "bad_magic", hex: BAD_MAGIC_HEX, probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Not an ASTC file (bad magic).") },
    Fixture { name: "zero_block", hex: ZERO_BLOCK_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Invalid ASTC header: block 0x4x1, image 4x4x1.") },
    Fixture { name: "zero_by", hex: ZERO_BY_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Invalid ASTC header: block 4x0x1, image 4x4x1.") },
    Fixture { name: "zero_bz", hex: ZERO_BZ_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Invalid ASTC header: block 4x4x0, image 4x4x1.") },
    Fixture { name: "zero_w", hex: ZERO_W_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Invalid ASTC header: block 4x4x1, image 0x4x1.") },
    Fixture { name: "zero_h", hex: ZERO_H_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Invalid ASTC header: block 4x4x1, image 4x0x1.") },
    Fixture { name: "dz2", hex: DZ2_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("Invalid ASTC header: block 4x4x1, image 4x4x2.") },
    Fixture { name: "too_large", hex: TOO_LARGE_HEX, probe: 100, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: Some("ASTC image is too large (4503599090499600 bytes).") },
    Fixture { name: "short_header", hex: SHORT_HEADER_HEX, probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: None },
    Fixture { name: "probe_short", hex: PROBE_SHORT_HEX, probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, packet_size: None, end: 0, oracle: true, stderr_contains: None },
];

// ---------------------------------------------------------------------------
// Demuxer driver (used by both the self-contained test and the ffprobe parity)
// ---------------------------------------------------------------------------

struct Demuxed {
    format_name: String,
    format_long_name: String,
    stream: Vec<(String, String)>,
    packets: Vec<Vec<(String, String)>>,
    end: i32,
}

fn run_demux(data: &[u8]) -> Result<Demuxed, i32> {
    let mut demux = AstcDemuxer::new();
    let mut ctx = AVFormatContext::new("x.astc");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io)?;

    let st = &ctx.streams[0];
    let stream = vec![
        ("index".to_string(), st.index.to_string()),
        ("codec_name".to_string(), "astc".to_string()),
        ("codec_type".to_string(), "video".to_string()),
        (
            "codec_tag".to_string(),
            format!("0x{:04X}", st.codecpar.codec_tag),
        ),
        ("width".to_string(), st.codecpar.width.to_string()),
        ("height".to_string(), st.codecpar.height.to_string()),
        ("pix_fmt".to_string(), "rgba".to_string()),
        (
            "time_base".to_string(),
            format!("{}/{}", st.time_base.num, st.time_base.den),
        ),
        ("duration_ts".to_string(), st.duration.to_string()),
        (
            "duration".to_string(),
            format!(
                "{:.6}",
                st.duration as f64 * st.time_base.num as f64 / st.time_base.den as f64
            ),
        ),
        (
            "extradata_size".to_string(),
            st.codecpar.extradata.len().to_string(),
        ),
    ];

    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                // Demuxer-owned packet fields (pts/dts/duration are left to
                // demux.c upstream).
                assert_eq!(pkt.stream_index, 0, "packet stream_index");
                assert_eq!(pkt.pos, 16, "packet pos");
                assert!(pkt.is_key(), "packet key flag");
                assert_eq!(pkt.flags & pkt_flag::CORRUPT, 0, "packet corrupt flag");
                assert_eq!(pkt.pts, AV_NOPTS_VALUE, "packet pts");
                assert_eq!(pkt.dts, AV_NOPTS_VALUE, "packet dts");
                assert_eq!(pkt.duration, 0, "packet duration");
                assert_eq!(
                    pkt.time_base,
                    AVRational::new(1, 1),
                    "packet time_base"
                );
                packets.push(vec![
                    ("stream_index".to_string(), pkt.stream_index.to_string()),
                    ("size".to_string(), pkt.size().to_string()),
                    ("pos".to_string(), pkt.pos.to_string()),
                    (
                        "flags".to_string(),
                        if pkt.is_key() {
                            "K__".to_string()
                        } else {
                            "___".to_string()
                        },
                    ),
                ]);
                assert!(
                    packets.len() <= 1,
                    "demuxer emitted more than one packet"
                );
            }
            Err(e) => {
                return Ok(Demuxed {
                    format_name: ctx.format_name,
                    format_long_name: ctx.format_long_name,
                    stream,
                    packets,
                    end: e,
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Self-contained test (no ffprobe needed)
// ---------------------------------------------------------------------------

#[test]
fn oracle_astc_demux() {
    for f in FIXTURES {
        let data = decode_hex(f.hex);
        let mut demux = AstcDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(
                Some(e),
                f.header_error,
                "{}: header error",
                f.name
            );
            assert!(
                ctx.streams.is_empty(),
                "{}: no stream on header error",
                f.name
            );
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(ctx.format_name, "astc", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            "ASTC (Adaptive Scalable Texture Compression)",
            "{}: long name",
            f.name
        );
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ASTC, "{}: codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.width, f.width, "{}: width", f.name);
        assert_eq!(st.codecpar.height, f.height, "{}: height", f.name);
        assert_eq!(st.codecpar.format, AV_PIX_FMT_RGBA, "{}: pix fmt", f.name);
        assert_eq!(
            st.codecpar.extradata,
            data[..16],
            "{}: extradata is the raw header",
            f.name
        );
        assert_eq!(st.duration, 1, "{}: duration", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 1), "{}: time base", f.name);
        assert_eq!(st.pts_wrap_bits, 64, "{}: pts wrap bits", f.name);

        let mut got = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    assert_eq!(pkt.stream_index, 0, "{}: pkt stream", f.name);
                    assert_eq!(pkt.pos, 16, "{}: pkt pos", f.name);
                    assert!(pkt.is_key(), "{}: pkt key", f.name);
                    assert_eq!(pkt.flags & pkt_flag::CORRUPT, 0, "{}: pkt corrupt", f.name);
                    assert_eq!(pkt.pts, AV_NOPTS_VALUE, "{}: pkt pts", f.name);
                    assert_eq!(pkt.dts, AV_NOPTS_VALUE, "{}: pkt dts", f.name);
                    assert_eq!(pkt.duration, 0, "{}: pkt duration", f.name);
                    assert_eq!(
                        pkt.time_base,
                        AVRational::new(1, 1),
                        "{}: pkt time base",
                        f.name
                    );
                    got.push((pkt.size(), pkt.data().to_vec()));
                    assert!(got.len() <= 1, "{}: too many packets", f.name);
                }
                Err(e) => {
                    assert_eq!(e, f.end, "{}: end error", f.name);
                    break;
                }
            }
        }
        match f.packet_size {
            Some(n) => {
                assert_eq!(got.len(), 1, "{}: packet count", f.name);
                assert_eq!(got[0].0, n, "{}: packet size", f.name);
                assert_eq!(
                    got[0].1,
                    data[16..16 + n],
                    "{}: packet payload",
                    f.name
                );
            }
            None => assert!(
                got.is_empty(),
                "{}: expected no packets (truncated)",
                f.name
            ),
        }
    }
}

#[test]
fn astc_probe_heuristics() {
    let hdr = |bx: u8, by: u8, bz: u8, w: u32, h: u32, dz: u32| {
        let mut b = [0u8; 16];
        b[..4].copy_from_slice(&[0x13, 0xAB, 0xA1, 0x5C]);
        b[4] = bx;
        b[5] = by;
        b[6] = bz;
        b[7..10].copy_from_slice(&w.to_le_bytes()[..3]);
        b[10..13].copy_from_slice(&h.to_le_bytes()[..3]);
        b[13..16].copy_from_slice(&dz.to_le_bytes()[..3]);
        b
    };
    // The probe only checks the magic and the 16-byte minimum.
    assert_eq!(AstcDemuxer::new().probe(&hdr(4, 4, 1, 4, 4, 1)), 100);
    assert_eq!(AstcDemuxer::new().probe(&hdr(0, 0, 0, 0, 0, 0)), 100);
    assert_eq!(AstcDemuxer::new().probe(&hdr(4, 4, 1, 4, 4, 1)[..15]), 0);
    assert_eq!(AstcDemuxer::new().probe(&[]), 0);
    let mut bad = hdr(4, 4, 1, 4, 4, 1);
    bad[3] = 0;
    assert_eq!(AstcDemuxer::new().probe(&bad), 0);
}

// ---------------------------------------------------------------------------
// Live ffprobe 9.1 parity
// ---------------------------------------------------------------------------

fn find_tool(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(format!("{name}.exe"));
        let cand = if cand.exists() { cand } else { dir.join(name) };
        if !cand.exists() {
            continue;
        }
        let out = Command::new(&cand).arg("-version").output().ok();
        let Some(out) = out else { continue };
        let mut txt = String::new();
        txt.push_str(&String::from_utf8_lossy(&out.stdout));
        txt.push_str(&String::from_utf8_lossy(&out.stderr));
        let lower = txt.to_ascii_lowercase();
        if lower.contains("rustmpeg") {
            continue;
        }
        if lower.contains("ffprobe version") || lower.contains("ffmpeg version") {
            if lower.contains(" 9.") || lower.contains(" n9.") || lower.contains("9.1") {
                return Some(cand);
            }
            if lower.contains("version") {
                return Some(cand);
            }
        }
    }
    None
}

fn ffprobe_run(ffprobe: &Path, path: &Path, args: &[&str]) -> (i32, String, String) {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error"]);
    cmd.args(args);
    cmd.arg(path);
    let out = cmd.output().expect("ffprobe spawn");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Parse ffprobe's `default=noprint_wrappers=1` key=value output, dropping
/// the DISPOSITION noise.
fn parse_kv(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("DISPOSITION:") {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            out.push((k.to_string(), v.to_string()));
        }
    }
    out
}

const STREAM_ARGS: &[&str] = &[
    "-show_streams",
    "-show_entries",
    "stream=index,codec_name,codec_type,width,height,pix_fmt,time_base,duration,duration_ts,extradata_size,codec_tag",
];
const PACKET_ARGS: &[&str] = &[
    "-show_packets",
    "-show_entries",
    "packet=stream_index,pts,dts,duration,size,pos,flags",
];

struct DirGuard(PathBuf);
impl Drop for DirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn astc_ffprobe_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe not found on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_astcdec_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let _guard = DirGuard(dir.clone());

    for f in FIXTURES.iter().filter(|f| f.oracle) {
        let data = decode_hex(f.hex);
        let path = dir.join(format!("{}.astc", f.name));
        std::fs::write(&path, &data).expect("fixture write");

        // Stream fields.
        let (rc, out, err) = ffprobe_run(&ffprobe, &path, STREAM_ARGS);
        if let Some(sub) = f.stderr_contains {
            assert!(
                err.contains(sub),
                "{}: ffprobe stderr should contain {sub:?}, got {err:?}",
                f.name
            );
        }
        if f.header_error.is_some() {
            assert_ne!(rc, 0, "{}: ffprobe should fail", f.name);
            assert!(out.is_empty(), "{}: ffprobe stdout empty", f.name);
            continue;
        }
        assert_eq!(rc, 0, "{}: ffprobe rc", f.name);
        let ff_stream = parse_kv(&out);

        // Our demuxer, driven the same way.
        let our = run_demux(&data).unwrap_or_else(|e| panic!("{}: demux: {e}", f.name));
        assert_eq!(our.format_name, "astc", "{}: format name", f.name);
        assert_eq!(
            our.format_long_name,
            "ASTC (Adaptive Scalable Texture Compression)",
            "{}: long name",
            f.name
        );
        assert_eq!(our.stream, ff_stream, "{}: stream fields", f.name);

        // Packet fields (the demuxer-owned subset).
        let (rc, out, _err) = ffprobe_run(&ffprobe, &path, PACKET_ARGS);
        assert_eq!(rc, 0, "{}: ffprobe packet rc", f.name);
        let ff_packets = parse_kv(&out);
        let keys = ["stream_index", "size", "pos", "flags"];
        let ff_owned: Vec<(String, String)> = ff_packets
            .into_iter()
            .filter(|(k, _)| keys.contains(&k.as_str()))
            .collect();
        assert_eq!(
            our.packets.len(),
            if f.packet_size.is_some() { 1 } else { 0 },
            "{}: packet count",
            f.name
        );
        if let Some(pkt) = our.packets.first() {
            assert_eq!(pkt, &ff_owned, "{}: packet fields", f.name);
        } else {
            assert!(ff_owned.is_empty(), "{}: ffprobe packets", f.name);
        }
        assert_eq!(our.end, f.end, "{}: end error", f.name);
    }
}
