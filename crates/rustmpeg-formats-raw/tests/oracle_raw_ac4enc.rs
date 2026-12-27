//! Oracle tests for the raw AC-4 muxer (`libavformat/ac4enc.c`, FFmpeg
//! release/9.1), ported in `rustmpeg_formats_raw::ac4enc`.
//!
//! # Oracles
//!
//! * **Embedded byte-exact fixtures** — the muxer is a stateless frame
//!   framer (sync word + size + payload + optional CRC), so the expected
//!   output is computed directly from the C source semantics and embedded
//!   as hex. The ffmpeg 9.1 CLI *cannot* mux raw AC-4: the generic
//!   `init_muxer` (libavformat/mux.c) rejects audio streams with
//!   `sample_rate <= 0`, and the raw AC-4 demuxer (`ac4dec.c`) does not set
//!   a sample rate (there is no AC-4 parser in the build, and no other
//!   demuxer produces `AV_CODEC_ID_AC4` with a sample rate). See
//!   "Documented limits".
//! * **Live ffprobe 9.1 demuxer parity** — the crafted fixtures are fed to
//!   `ffprobe -f ac4 -show_packets`; the packet sizes/positions must match
//!   `Ac4Demuxer` exactly. This validates the fixture framing against the
//!   real 9.1 demuxer.
//! * **Live ffprobe 9.1 round-trip** — the muxer output is fed back to
//!   ffprobe, which must recover the original packet sizes (validates the
//!   framing, including the extended-size form and the CRC trailing bytes).
//!
//! The ffprobe/ffmpeg binaries are located by walking `PATH` at test time;
//! binaries whose `-version` mentions "rustmpeg" are skipped. When no
//! ffprobe is found the live oracles are skipped (the embedded fixtures
//! still run).
//!
//! # Upstream traps covered
//!
//! * `pkt->size >= 0xffff` (not `>`) triggers the `0xFFFF` + 24-bit size
//!   form: 65534 uses the 16-bit form, 65535 uses the extended form.
//! * `avio_wb24` truncates the size to 24 bits (a 16 MiB payload is framed
//!   with extended size 0).
//! * The CRC is computed over the payload only, with
//!   `av_crc(AV_CRC_16_ANSI, 0, ...)`, and written little-endian. The
//!   local `av_crc_with(Crc16Ansi, ..)` returns the same byte-swapped word
//!   as C (the AC-3/FLAC encoders `av_bswap16` it back), so the raw `u16`
//!   is written directly.
//! * Empty packets produce no bytes at all (not even a sync word).
//! * `write_crc` is an `AV_OPT_TYPE_BOOL` defaulting to 0.
//!
//! # Documented limits
//!
//! * The ffmpeg 9.1 CLI cannot mux raw AC-4 (generic `init_muxer`
//!   sample-rate check + no AC-4 parser/encoder), so the byte-exact
//!   fixtures are computed from the C source, not captured from the CLI.
//!   The live ffprobe oracles still validate the framing against the real
//!   9.1 demuxer.
//! * The generic `init_muxer` audio checks (`sample_rate > 0`,
//!   `block_align`) are not modelled by the local `OutputFormat` trait
//!   (they live in the muxer core, not in `ac4enc.c`).
//! * `av_log` diagnostics are not modelled; error codes are.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AC4, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::ac4::Ac4Demuxer;
use rustmpeg_formats_raw::ac4enc::{
    AC4_MUXER_AUDIO_CODEC, AC4_MUXER_EXTENSIONS, AC4_MUXER_FLAGS, AC4_MUXER_FLAGS_INTERNAL,
    AC4_MUXER_MIME_TYPE, AC4_MUXER_SUBTITLE_CODEC, AC4_MUXER_VIDEO_CODEC, Ac4Muxer,
};
use rustmpeg_util::{av_crc_with, AvCrcId, AVPacket, AVERROR_EOF};

// ---------------------------------------------------------------------------
// Embedded fixtures
// ---------------------------------------------------------------------------

/// Input packet payloads, concatenated (hex). The first packet is empty
/// (the muxer drops it before writing anything).
const PACKETS_HEX: &str = concat!(
    "01",
    "01020304",
    "00010203040506070809",
    "00112233445566778899aabbccddeeff",
);

/// Payload lengths in order (the first is the empty packet).
const PACKET_SIZES: &[usize] = &[0, 1, 4, 10, 16];

/// Expected muxer output with `write_crc = 0` (hex).
const NO_CRC_HEX: &str = concat!(
    // 1-byte payload
    "ac40000101",
    // 4-byte payload
    "ac40000401020304",
    // 10-byte payload
    "ac40000a00010203040506070809",
    // 16-byte payload
    "ac40001000112233445566778899aabbccddeeff",
);

/// Expected muxer output with `write_crc = 1` (hex). The trailing two
/// bytes of each frame are the CRC-16/ANSI of the payload, written
/// little-endian (the byte-swapped `av_crc` word).
const CRC_HEX: &str = concat!(
    // 1-byte payload 0x01: crc word 0x0580 -> bytes 80 05
    "ac410001018005",
    // 4-byte payload 01020304: crc word 0x339E -> bytes 9e 33
    "ac410004010203049e33",
    // 10-byte payload 00010203040506070809: crc word 0x9B0C -> bytes 0c 9b
    "ac41000a000102030405060708090c9b",
    // 16-byte payload 00112233445566778899aabbccddeeff: crc word 0x620B -> bytes 0b 62
    "ac41001000112233445566778899aabbccddeeff0b62",
);

/// CRC-16/ANSI known-answer payload and the raw `av_crc` word.
const CRC_KAT_PAYLOAD: &str = "313233343536373839"; // "123456789"
const CRC_KAT_WORD: u16 = 0xE8FE; // bswap16(0xFEE8), the C check value

fn from_hex(s: &str) -> Vec<u8> {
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

fn hex(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for b in data {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Split the concatenated fixture into the individual packet payloads.
fn fixture_packets() -> Vec<Vec<u8>> {
    let data = from_hex(PACKETS_HEX);
    let mut out = Vec::new();
    let mut off = 0;
    for &n in PACKET_SIZES {
        out.push(data[off..off + n].to_vec());
        off += n;
    }
    assert_eq!(off, data.len());
    out
}

/// Reference frame builder mirroring `ac4_write_packet` (used to generate
/// the large boundary fixtures; the small fixtures are embedded as hex).
fn frame(payload: &[u8], write_crc: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0xAC, if write_crc { 0x41 } else { 0x40 }]);
    let n = payload.len();
    if n >= 0xFFFF {
        out.extend_from_slice(&[0xFF, 0xFF]);
        out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
    } else {
        out.extend_from_slice(&[(n >> 8) as u8, n as u8]);
    }
    out.extend_from_slice(payload);
    if write_crc {
        let crc = av_crc_with(AvCrcId::Crc16Ansi, 0, payload) as u16;
        out.extend_from_slice(&crc.to_le_bytes());
    }
    out
}

fn mux_packets(packets: &[&[u8]], write_crc: bool) -> Vec<u8> {
    let mut ctx = AVFormatContext::new("out.ac4");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_AC4;
    st.codecpar.sample_rate = 48000;
    let mut mux = Ac4Muxer::with_write_crc(write_crc);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    for p in packets {
        let pkt = AVPacket::new(p);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    io.into_bytes()
}

// ---------------------------------------------------------------------------
// Embedded byte-exact fixtures
// ---------------------------------------------------------------------------

#[test]
fn ac4_muxer_registration() {
    let mux = Ac4Muxer::new();
    assert_eq!(mux.name(), "ac4");
    assert_eq!(mux.long_name(), "raw AC-4");
    assert!(!mux.write_crc);
    assert!(Ac4Muxer::with_write_crc(true).write_crc);
    assert_eq!(AC4_MUXER_FLAGS_INTERNAL, 0b1100);
    assert_eq!(AC4_MUXER_FLAGS, 0x0080);
    assert_eq!(AC4_MUXER_MIME_TYPE, "audio/ac4");
    assert_eq!(AC4_MUXER_EXTENSIONS, "ac4");
    assert_eq!(AC4_MUXER_AUDIO_CODEC, AV_CODEC_ID_AC4);
    assert_eq!(AC4_MUXER_VIDEO_CODEC, 0); // AV_CODEC_ID_NONE
    assert_eq!(AC4_MUXER_SUBTITLE_CODEC, 0);
}

#[test]
fn ac4_muxer_byte_exact_fixtures() {
    let packets = fixture_packets();
    let refs: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();

    let out = mux_packets(&refs, false);
    let want = from_hex(NO_CRC_HEX);
    assert_eq!(hex(&out), NO_CRC_HEX, "write_crc=0");
    assert_eq!(out, want, "write_crc=0");

    let out = mux_packets(&refs, true);
    let want = from_hex(CRC_HEX);
    assert_eq!(hex(&out), CRC_HEX, "write_crc=1");
    assert_eq!(out, want, "write_crc=1");
}

#[test]
fn ac4_muxer_crc_known_answer() {
    let payload = from_hex(CRC_KAT_PAYLOAD);
    let word = av_crc_with(AvCrcId::Crc16Ansi, 0, &payload);
    assert_eq!(word, u32::from(CRC_KAT_WORD), "av_crc word");
    // The muxer writes the raw word little-endian: FE E8 for "123456789".
    let out = mux_packets(&[&payload], true);
    assert_eq!(&out[out.len() - 2..], &[0xFE, 0xE8]);
    assert_eq!(out, frame(&payload, true));
}

#[test]
fn ac4_muxer_extended_size_boundaries() {
    // 0xFFFE -> 16-bit form; 0xFFFF and 0x10000 -> extended form.
    let sizes = [0xFFFEusize, 0xFFFF, 0x10000];
    let mut packets = Vec::new();
    for (i, &n) in sizes.iter().enumerate() {
        packets.push(vec![0x40u8.wrapping_add(i as u8); n]);
    }
    let refs: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
    for crc in [false, true] {
        let out = mux_packets(&refs, crc);
        let mut want = Vec::new();
        for p in &packets {
            want.extend_from_slice(&frame(p, crc));
        }
        assert_eq!(out, want, "crc={crc}");
    }
    // Spot-check the framing bytes of the extended form: 0xFFFE uses the
    // 16-bit form, 0xFFFF the extended form with 24-bit size 0x0000FFFF,
    // 0x10000 the extended form with 24-bit size 0x00010000.
    let out = mux_packets(&refs, false);
    assert_eq!(&out[..4], &[0xAC, 0x40, 0xFF, 0xFE]);
    let off = 4 + 0xFFFE;
    assert_eq!(&out[off..off + 7], &[0xAC, 0x40, 0xFF, 0xFF, 0x00, 0xFF, 0xFF]);
    let off = off + 7 + 0xFFFF;
    assert_eq!(&out[off..off + 7], &[0xAC, 0x40, 0xFF, 0xFF, 0x01, 0x00, 0x00]);
}

#[test]
fn ac4_muxer_size_24bit_truncation() {
    // avio_wb24(pb, pkt->size) keeps only the low 24 bits: a 16 MiB
    // payload is framed with extended size 0.
    let payload = vec![0xDDu8; 0x100_0000];
    let out = mux_packets(&[&payload], false);
    assert_eq!(&out[..7], &[0xAC, 0x40, 0xFF, 0xFF, 0x00, 0x00, 0x00]);
    assert_eq!(out.len(), 7 + payload.len());
    assert_eq!(&out[7..], &payload[..]);
}

#[test]
fn ac4_muxer_empty_packet() {
    for crc in [false, true] {
        assert!(mux_packets(&[b""], crc).is_empty(), "crc={crc}");
    }
}

#[test]
fn ac4_muxer_write_header_errors() {
    // No streams: the generic init_muxer "No streams to mux" check.
    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::new_writable();
    assert_eq!(Ac4Muxer::new().write_header(&mut ctx, &mut io), Err(-22));
    assert!(io.as_bytes().is_empty());

    // With a stream: no file header, format name set.
    let mut ctx = AVFormatContext::new("out.ac4");
    ctx.new_stream().codecpar.codec_id = AV_CODEC_ID_AC4;
    let mut io = MemoryIo::new_writable();
    Ac4Muxer::new().write_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.format_name, "ac4");
    assert_eq!(ctx.format_long_name, "raw AC-4");
    assert!(io.as_bytes().is_empty());
}

// ---------------------------------------------------------------------------
// Live ffprobe 9.1 oracles
// ---------------------------------------------------------------------------

/// Walk `PATH` for `name`, skipping rustmpeg shadow builds (whose
/// `-version` mentions "rustmpeg").
fn find_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(&exe);
        if !candidate.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&candidate).arg("-version").output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        if text.contains("rustmpeg") {
            continue;
        }
        return Some(candidate);
    }
    None
}

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rustmpeg_ac4enc_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One crafted AC-4 stream: AC40 frames (no CRC) with the given payloads.
fn craft_ac4(payloads: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in payloads {
        out.extend_from_slice(&frame(p, false));
    }
    out
}

/// Parse `ffprobe -show_packets -show_entries packet=size,pos` output into
/// (size, pos) pairs.
fn ffprobe_packets(ffprobe: &Path, file: &Path) -> Vec<(i64, i64)> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-f",
            "ac4",
            "-show_packets",
            "-show_entries",
            "packet=size,pos",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(file)
        .output()
        .unwrap_or_else(|e| panic!("ffprobe {file:?}: {e}"));
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    let mut pkts = Vec::new();
    let (mut size, mut pos) = (-1i64, -1i64);
    let mut have = 0u8;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some(v) = line.strip_prefix("size=") {
            size = v.parse().unwrap();
            have |= 1;
        } else if let Some(v) = line.strip_prefix("pos=") {
            pos = v.parse().unwrap();
            have |= 2;
        }
        if have == 3 {
            pkts.push((size, pos));
            have = 0;
        }
    }
    pkts
}

/// Our demuxer's (size, pos) pairs for the same bytes.
fn our_demux_packets(data: &[u8]) -> Vec<(i64, i64)> {
    let mut demux = Ac4Demuxer::new();
    let mut ctx = AVFormatContext::new("in.ac4");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut out = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => out.push((p.size() as i64, p.pos)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    out
}

#[test]
fn ac4_demux_ffprobe_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let dir = TmpDir::new("parity");
    let payloads = fixture_packets();
    let data = craft_ac4(&payloads);
    let file = dir.path("in.ac4");
    std::fs::write(&file, &data).unwrap();

    let ours = our_demux_packets(&data);
    let theirs = ffprobe_packets(&ffprobe, &file);
    assert_eq!(ours, theirs, "ffprobe packet size/pos parity");
    // The crafted file has one frame per fixture packet, including the
    // empty one (the demuxer emits it; only the muxer drops it).
    assert_eq!(ours.len(), PACKET_SIZES.len());
}

#[test]
fn ac4_muxer_ffprobe_roundtrip() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let dir = TmpDir::new("roundtrip");
    let payloads = fixture_packets();
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();

    for crc in [false, true] {
        let muxed = mux_packets(&refs, crc);
        let file = dir.path(if crc { "out_crc.ac4" } else { "out.ac4" });
        std::fs::write(&file, &muxed).unwrap();

        // ffprobe must recover the original packet sizes (the empty packet
        // is dropped, and the CRC bytes are consumed by the demuxer).
        let theirs = ffprobe_packets(&ffprobe, &file);
        let sizes: Vec<i64> = theirs.iter().map(|&(s, _)| s).collect();
        let want: Vec<i64> = payloads
            .iter()
            .filter(|p| !p.is_empty())
            .map(|p| p.len() as i64)
            .collect();
        assert_eq!(sizes, want, "roundtrip crc={crc}");

        // And our demuxer must agree with ffprobe on the muxer output.
        assert_eq!(our_demux_packets(&muxed), theirs, "crc={crc}");
    }
}

#[test]
fn ac4_muxer_ffprobe_extended_size_roundtrip() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let dir = TmpDir::new("ext");
    let sizes = [0xFFFEusize, 0xFFFF, 0x10000];
    let payloads: Vec<Vec<u8>> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| vec![0x40u8.wrapping_add(i as u8); n])
        .collect();
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();

    for crc in [false, true] {
        let muxed = mux_packets(&refs, crc);
        let file = dir.path(if crc { "ext_crc.ac4" } else { "ext.ac4" });
        std::fs::write(&file, &muxed).unwrap();

        let theirs = ffprobe_packets(&ffprobe, &file);
        let got: Vec<i64> = theirs.iter().map(|&(s, _)| s).collect();
        let want: Vec<i64> = sizes.iter().map(|&n| n as i64).collect();
        assert_eq!(got, want, "extended-size roundtrip crc={crc}");
    }
}
