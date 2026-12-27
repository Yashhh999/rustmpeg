//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for the
//! ASTC muxer ported from release/9.1 `libavformat/astcenc.c`
//! (`ff_astc_muxer`).
//!
//! Fixtures are real `.astc` files produced by the system ffmpeg 9.1
//! (`-c:v astc -f astc`), embedded as hex. The muxer is byte-exact by
//! construction (16-byte extradata header + raw packet), so the primary
//! oracle is a demux -> mux round trip that must reproduce the fixture byte
//! for byte. A second test drives the real ffprobe 9.1 over the fixture and
//! compares the demuxer's stream/packet fields against it.
//!
//! ffprobe is located by walking PATH; binaries whose `-version` mentions
//! "rustmpeg" (the workspace's own CLI) are skipped. When no oracle binary
//! is available the ffprobe test is skipped.
//!
//! What the demuxer owns vs. what demux.c adds (same convention as the other
//! `oracle_raw_*` tests):
//! * pts/dts interpolation and the video packet duration are produced by
//!   `compute_pkt_fields()` in libavformat/demux.c. The tests assert the
//!   demuxer leaves pts/dts = `AV_NOPTS_VALUE` and duration 0.
//! * The `K` flag is set by the demuxer itself (`astc_read_packet`).
//! * The stream `duration` (1) and `time_base` (1/1) are demuxer-owned.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ASTC, AV_CODEC_ID_NONE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_format_core::mux::AVFMT_NOTIMESTAMPS;
use rustmpeg_util::{
    AVERROR_EOF, AVPacket, AVRational, AV_NOPTS_VALUE, pixfmt::AV_PIX_FMT_RGBA,
};

use rustmpeg_formats_raw::astc::AstcDemuxer;
// Full paths: `astcenc` is not re-exported at the crate root.
use rustmpeg_formats_raw::astcenc::{
    AstcMuxer, ASTC_MUXER_AUDIO_CODEC, ASTC_MUXER_EXTENSIONS, ASTC_MUXER_FLAGS,
    ASTC_MUXER_FLAGS_INTERNAL, ASTC_MUXER_MIME_TYPE, ASTC_MUXER_SUBTITLE_CODEC,
    ASTC_MUXER_VIDEO_CODEC, FF_OFMT_FLAG_MAX_ONE_OF_EACH, FF_OFMT_FLAG_ONLY_DEFAULT_CODECS,
};

/// Real ffmpeg 9.1 `.astc` output (144 bytes), embedded as hex.
const FIXTURE_10X10: &str = concat!(
    "13 ab a1 5c 0a 0a 01 21 00 00 11 00 00 01 00 00 ",
    "44 73 6f 25 28 01 21 00 88 1f 1f 0f 07 07 03 00 ",
    "06 05 41 80 10 00 ff 0f 00 30 33 ff 0f 00 30 33 ",
    "65 71 6f 2d 29 01 21 a4 00 42 80 01 0e 78 e0 87 ",
    "fc fd ff ff ff ff ff ff ff ff ff ff ff ff ff ff ",
    "45 f1 f8 41 3f f0 82 c7 f1 2c 00 1b 6c 80 ff 01 ",
    "51 05 81 00 82 80 71 06 f6 f8 f0 80 14 76 38 12 ",
    "69 71 6f 2d 6b 01 33 21 11 c2 18 63 0c ce 39 00 ",
    "69 09 22 f0 1f 80 f2 1f be de ff ff 7f 00 e1 ff "
);

/// Real ffmpeg 9.1 `.astc` output (784 bytes), embedded as hex.
const FIXTURE_8X8: &str = concat!(
    "13 ab a1 5c 08 08 01 40 00 00 30 00 00 01 00 00 ",
    "fc fd ff ff ff ff ff ff 00 00 00 00 00 00 ff ff ",
    "44 05 03 00 00 01 80 00 3f 1f 0f 07 03 01 00 00 ",
    "44 05 01 02 02 00 80 00 ff ff ff ff ff ff 7f 3f ",
    "fc fd ff ff ff ff ff ff 00 00 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff ff ff ff ff 00 00 ff ff ",
    "44 05 01 02 02 00 80 00 00 00 00 00 00 00 00 01 ",
    "44 05 03 00 00 01 80 00 01 03 07 0f 1f 3f ff ff ",
    "fc fd ff ff ff ff ff ff ff ff ff ff ff ff ff ff ",
    "44 05 00 fe 01 00 00 00 03 03 01 01 00 00 00 00 ",
    "44 05 03 00 00 01 80 00 ff ff ff ff ff ff 7f 3f ",
    "fc fd ff ff ff ff ff ff ff ff 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff 00 00 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff ff ff ff ff 00 00 ff ff ",
    "fc fd ff ff ff ff ff ff 00 00 ff ff 00 00 ff ff ",
    "44 05 03 00 00 01 80 00 00 00 00 00 00 00 00 01 ",
    "44 05 00 fe 01 00 00 00 1f 1f 3f 3f 7f 7f ff ff ",
    "44 05 00 fe 01 00 00 00 07 07 07 07 07 07 07 03 ",
    "fc fd ff ff ff ff ff ff 00 00 ff ff ff ff ff ff ",
    "fc fd ff ff ff ff ff ff ff ff 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff 00 00 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff ff ff ff ff 00 00 ff ff ",
    "fc fd ff ff ff ff ff ff 00 00 ff ff 00 00 ff ff ",
    "fc fd ff ff ff ff ff ff ff ff 00 00 00 00 ff ff ",
    "44 05 00 fe 01 00 00 00 0f 0f 0f 0f 0f 0f 0f 1f ",
    "06 00 00 fe 01 00 00 00 00 00 00 00 3f 00 3f 00 ",
    "fc fd ff ff ff ff ff ff 00 00 ff ff ff ff ff ff ",
    "fc fd ff ff ff ff ff ff ff ff 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff 00 00 00 00 ff ff ff ff ",
    "fc fd ff ff ff ff ff ff ff ff ff ff 00 00 ff ff ",
    "fc fd ff ff ff ff ff ff 00 00 ff ff 00 00 ff ff ",
    "fc fd ff ff ff ff ff ff ff ff 00 00 00 00 ff ff ",
    "06 00 00 fe 01 00 00 00 00 00 00 00 ff 00 ff 00 ",
    "65 30 06 25 08 91 96 01 22 02 88 47 4f 01 03 03 ",
    "16 90 20 10 90 48 22 1d 20 93 00 c0 6c 47 b6 7f ",
    "06 90 20 30 02 90 96 47 00 80 09 02 60 63 e8 c3 ",
    "ce 08 32 15 e0 1f e0 9f 1c 27 27 27 27 00 00 00 ",
    "ce 08 32 f5 1f 1e a0 fe 1f d8 d8 d8 d8 00 00 00 ",
    "06 90 20 10 20 01 00 90 22 60 80 08 9f e0 a7 62 ",
    "06 90 20 30 02 00 d0 03 3a 12 80 28 9f 9c 17 3c ",
    "44 0d 32 f5 3f 7e 40 04 f0 f0 f0 f0 3f 1f 1f 1f ",
    "ce c8 96 09 00 00 22 38 00 00 00 00 00 27 27 27 ",
    "24 d3 1e 2d 20 01 a1 a5 00 84 40 60 70 78 e0 f1 ",
    "24 cd 96 01 12 40 14 09 00 bf ff ff ff 87 c3 e1 ",
    "ce c8 96 01 00 48 00 09 0e 00 00 00 00 27 27 27 ",
    "ce c8 96 21 92 00 00 8e 04 00 00 00 00 d8 d8 d8 ",
    "dd c8 96 01 40 04 00 e0 08 22 00 00 00 90 c8 0a ",
    "44 ad e4 21 03 24 20 05 ff 3f 1f 0f 07 fe ff ff ",
    "ce c8 96 21 92 48 22 00 15 00 00 00 00 d8 d8 d8 "
);

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    hex: &'static str,
    bx: u8,
    by: u8,
    w: u32,
    h: u32,
}

const FIXTURES: &[Fixture] = &[
    // 33x17 image, 10x10 blocks: non-multiple dimensions exercise the
    // demuxer's ceil() block count (4 x 2 blocks = 128 payload bytes).
    Fixture {
        name: "real_10x10",
        hex: FIXTURE_10X10,
        bx: 10,
        by: 10,
        w: 33,
        h: 17,
    },
    // 64x48 testsrc image, 8x8 blocks: 8 x 6 blocks = 768 payload bytes.
    Fixture {
        name: "real_8x8",
        hex: FIXTURE_8X8,
        bx: 8,
        by: 8,
        w: 64,
        h: 48,
    },
];

fn decode_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(
            u8::from_str_radix(tok, 16)
                .unwrap_or_else(|e| panic!("bad hex token {tok}: {e}")),
        );
    }
    out
}

/// `ceil(w/bx) * ceil(h/by) * 16` — the single image packet size.
fn payload_len(f: &Fixture) -> usize {
    let bw = (u64::from(f.w) + u64::from(f.bx) - 1) / u64::from(f.bx);
    let bh = (u64::from(f.h) + u64::from(f.by) - 1) / u64::from(f.by);
    usize::try_from(bw * bh * 16).unwrap()
}

// ---------------------------------------------------------------------------
// ffprobe 9.1 oracle discovery (walk PATH, skip the Rust CLI)
// ---------------------------------------------------------------------------

/// Accept a real `FFmpeg` binary; reject the workspace's own `rustmpeg` CLI.
fn is_oracle_binary(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    match Command::new(candidate).arg("-version").output() {
        Ok(o) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            let lower = text.to_lowercase();
            o.status.success()
                && lower.contains("ffmpeg")
                && lower.contains("version")
                && !lower.contains("rustmpeg")
        }
        Err(_) => false,
    }
}

/// Walk PATH (plus the Gyan 9.1 fallback) for `ffprobe`.
fn find_ffprobe() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(exe));
        }
        candidates.push(p);
    }
    if let Ok(paths) = std::env::var("PATH") {
        for dir in paths.split(std::path::MAIN_SEPARATOR) {
            if !dir.is_empty() {
                candidates.push(Path::new(dir).join(exe));
            }
        }
    }
    // Known Gyan 9.1 full-build location (fallback when PATH is stripped).
    candidates.push(
        PathBuf::from(
            r"C:\Users\gupta\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin",
        )
        .join(exe),
    );
    candidates.into_iter().find(|c| is_oracle_binary(c))
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct FfprobeRef {
    format: Vec<(String, String)>,
    streams: Vec<Vec<(String, String)>>,
    packets: Vec<Vec<(String, String)>>,
}

impl FfprobeRef {
    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn packet_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.packets
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Parse `ffprobe -of default=noprint_wrappers=0` `[SECTION]` / `key=value`
/// output (the wrappers must stay on so sections are distinguishable).
fn parse_ffprobe(text: &str) -> FfprobeRef {
    #[derive(PartialEq)]
    enum Mode {
        None,
        Format,
        Stream,
        Packet,
    }
    let mut r = FfprobeRef::default();
    let mut mode = Mode::None;
    let mut stream: Vec<(String, String)> = Vec::new();
    let mut packet: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        match line {
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[PACKET]" => {
                packet.clear();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut packet));
                mode = Mode::None;
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Packet => packet.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

fn parse_i64(v: Option<&str>) -> Option<i64> {
    v.and_then(|s| s.parse::<i64>().ok())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Demux a real ffmpeg 9.1 `.astc` file and mux it back: the output must be
/// byte-identical to the fixture (the muxer writes the 16-byte extradata
/// header verbatim, then the raw packet).
#[test]
fn oracle_astc_mux_roundtrip_byte_identical() {
    for f in FIXTURES {
        let data = decode_hex(f.hex);

        let mut demux = AstcDemuxer::new();
        let mut in_ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut in_ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: demux header {e}", f.name));
        let pkt = demux
            .read_packet(&mut in_ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: demux packet {e}", f.name));
        assert_eq!(pkt.size(), payload_len(f), "{}: payload size", f.name);

        let mut mux = AstcMuxer::new();
        let mut out_ctx = AVFormatContext::new(f.name);
        out_ctx.streams = in_ctx.streams.clone();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut out_ctx, &mut out)
            .expect("astc mux header");
        mux.write_packet(&mut out_ctx, &mut out, &pkt)
            .expect("astc mux packet");
        mux.write_trailer(&mut out_ctx, &mut out)
            .expect("astc mux trailer");

        assert_eq!(
            out.into_bytes(),
            data,
            "{}: demux -> mux round trip is not byte-identical to ffmpeg 9.1",
            f.name
        );
    }
}

/// Demuxer-owned stream/packet fields checked against independently computed
/// expectations (header bytes + `ceil()` block count).
#[test]
fn oracle_astc_demux_fields() {
    for f in FIXTURES {
        let data = decode_hex(f.hex);
        let mut demux = AstcDemuxer::new();
        assert_eq!(demux.probe(&data), 100, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header {e}", f.name));
        assert_eq!(ctx.format_name, "astc", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            "ASTC (Adaptive Scalable Texture Compression)",
            "{}: long name",
            f.name
        );
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ASTC, "{}: codec", f.name);
        assert_eq!(
            st.codecpar.width,
            i32::try_from(f.w).unwrap(),
            "{}: width",
            f.name
        );
        assert_eq!(
            st.codecpar.height,
            i32::try_from(f.h).unwrap(),
            "{}: height",
            f.name
        );
        assert_eq!(st.codecpar.format, AV_PIX_FMT_RGBA, "{}: pix fmt", f.name);
        assert_eq!(st.codecpar.extradata.len(), 16, "{}: extradata size", f.name);
        assert_eq!(st.codecpar.extradata, &data[..16], "{}: extradata", f.name);
        assert_eq!(st.duration, 1, "{}: duration", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 1), "{}: time base", f.name);

        let pkt = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: packet {e}", f.name));
        assert_eq!(pkt.stream_index, 0, "{}: pkt stream", f.name);
        assert_eq!(pkt.size(), payload_len(f), "{}: pkt size", f.name);
        assert_eq!(pkt.pos, 16, "{}: pkt pos", f.name);
        assert_eq!(pkt.data(), &data[16..], "{}: pkt payload", f.name);
        assert!(pkt.is_key(), "{}: pkt key", f.name);
        // Left to demux.c's compute_pkt_fields.
        assert_eq!(pkt.pts, AV_NOPTS_VALUE, "{}: pkt pts", f.name);
        assert_eq!(pkt.dts, AV_NOPTS_VALUE, "{}: pkt dts", f.name);
        assert_eq!(pkt.duration, 0, "{}: pkt duration", f.name);

        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).map(|_| ()),
            Err(AVERROR_EOF),
            "{}: end error",
            f.name
        );
    }
}

/// Drive the real ffprobe 9.1 over each fixture and compare the demuxer's
/// owned fields. Skipped when no oracle binary is available.
#[allow(clippy::too_many_lines)] // one assertion block per demuxer-owned field
#[test]
fn oracle_astc_ffprobe_differential() {
    let Some(ffprobe) = find_ffprobe() else {
        println!("ffprobe 9.1 oracle not found on PATH; skipping differential test");
        return;
    };
    println!("using ffprobe oracle: {}", ffprobe.display());

    for f in FIXTURES {
        let data = decode_hex(f.hex);
        let path = std::env::temp_dir().join(format!(
            "rustmpeg_astcenc_{}_{}.astc",
            std::process::id(),
            f.name
        ));
        std::fs::write(&path, &data).expect("write fixture");
        let out = Command::new(&ffprobe)
            .args([
                "-hide_banner",
                "-v",
                "error",
                "-f",
                "astc",
                "-show_format",
                "-show_streams",
                "-show_packets",
                "-of",
                "default=noprint_wrappers=0",
            ])
            .arg(&path)
            .output()
            .expect("run ffprobe");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "{}: ffprobe failed: {}",
            f.name,
            String::from_utf8_lossy(&out.stderr)
        );
        let r = parse_ffprobe(&String::from_utf8_lossy(&out.stdout));

        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header {e}", f.name));
        let st = &ctx.streams[0];

        // Format fields.
        assert_eq!(r.format_field("format_name"), Some("astc"), "{}: oracle format name", f.name);
        assert_eq!(
            r.format_field("format_long_name"),
            Some("ASTC (Adaptive Scalable Texture Compression)"),
            "{}: oracle long name",
            f.name
        );
        assert_eq!(ctx.format_name, "astc", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            "ASTC (Adaptive Scalable Texture Compression)",
            "{}: long name",
            f.name
        );

        // Stream fields owned by the demuxer.
        assert_eq!(r.stream_field(0, "codec_name"), Some("astc"), "{}: oracle codec", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("video"), "{}: oracle type", f.name);
        assert_eq!(
            parse_i64(r.stream_field(0, "width")),
            Some(i64::from(st.codecpar.width)),
            "{}: oracle width",
            f.name
        );
        assert_eq!(
            parse_i64(r.stream_field(0, "height")),
            Some(i64::from(st.codecpar.height)),
            "{}: oracle height",
            f.name
        );
        assert_eq!(r.stream_field(0, "pix_fmt"), Some("rgba"), "{}: oracle pix fmt", f.name);
        assert_eq!(st.codecpar.format, AV_PIX_FMT_RGBA, "{}: pix fmt", f.name);
        assert_eq!(r.stream_field(0, "time_base"), Some("1/1"), "{}: oracle tb", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 1), "{}: time base", f.name);
        assert_eq!(
            parse_i64(r.stream_field(0, "duration_ts")),
            Some(st.duration),
            "{}: oracle duration",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "extradata_size")
                .and_then(|v| v.parse::<usize>().ok()),
            Some(st.codecpar.extradata.len()),
            "{}: oracle extradata size",
            f.name
        );
        assert_eq!(r.stream_field(0, "codec_tag"), Some("0x0000"), "{}: oracle tag", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);

        // Packet fields owned by the demuxer.
        let pkt = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: packet {e}", f.name));
        assert_eq!(
            parse_i64(r.packet_field(0, "stream_index")),
            Some(i64::from(pkt.stream_index)),
            "{}: oracle pkt stream",
            f.name
        );
        assert_eq!(
            r.packet_field(0, "size").and_then(|v| v.parse::<usize>().ok()),
            Some(pkt.size()),
            "{}: oracle pkt size",
            f.name
        );
        assert_eq!(
            parse_i64(r.packet_field(0, "pos")),
            Some(pkt.pos),
            "{}: oracle pkt pos",
            f.name
        );
        assert!(
            r.packet_field(0, "flags").unwrap_or("").contains('K'),
            "{}: oracle pkt key",
            f.name
        );
        assert!(pkt.is_key(), "{}: pkt key", f.name);
        // pts/dts/duration are filled by demux.c's compute_pkt_fields, not the
        // demuxer: the port leaves them at the AVPacket defaults.
        assert_eq!(pkt.pts, AV_NOPTS_VALUE, "{}: pkt pts", f.name);
        assert_eq!(pkt.dts, AV_NOPTS_VALUE, "{}: pkt dts", f.name);
        assert_eq!(pkt.duration, 0, "{}: pkt duration", f.name);
    }
}

/// Byte-exact golden: hand-crafted extradata + packet must produce exactly
/// `extradata[..16] || packet`.
#[test]
fn astc_mux_golden() {
    let ed = [0x13, 0xAB, 0xA1, 0x5C, 4, 4, 1, 8, 0, 0, 8, 0, 0, 1, 0, 0];
    let payload = [0xDE, 0xAD, 0xBE, 0xEF];
    let mut ctx = AVFormatContext::new("out.astc");
    let st = ctx.new_stream();
    st.codecpar.extradata = ed.to_vec();
    let mut mux = AstcMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let pkt = AVPacket::new(&payload);
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    let mut want = ed.to_vec();
    want.extend_from_slice(&payload);
    assert_eq!(out.into_bytes(), want);
}

/// Error paths: no streams, short extradata, second image.
#[test]
fn astc_mux_errors() {
    // No streams: upstream indexes streams[0] (UB); the port returns EINVAL.
    let mut ctx = AVFormatContext::new("out.astc");
    let mut mux = AstcMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-22));
    assert_eq!(out.as_bytes(), []);

    // Short extradata (< 16 bytes).
    for len in [0usize, 1, 15] {
        let mut ctx = AVFormatContext::new("out.astc");
        let st = ctx.new_stream();
        st.codecpar.extradata = vec![0x5C; len];
        let mut mux = AstcMuxer::new();
        let mut out = MemoryIo::new_writable();
        assert_eq!(
            mux.write_header(&mut ctx, &mut out),
            Err(-22),
            "len {len}"
        );
        assert!(out.as_bytes().is_empty(), "len {len}");
    }

    // Second packet rejected; the first packet's bytes are untouched.
    let mut ctx = AVFormatContext::new("out.astc");
    let st = ctx.new_stream();
    st.codecpar.extradata = vec![0x13, 0xAB, 0xA1, 0x5C, 4, 4, 1, 8, 0, 0, 8, 0, 0, 1, 0, 0];
    let mut mux = AstcMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let pkt = AVPacket::new(&[1, 2, 3]);
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    let before = out.as_bytes().to_vec();
    assert_eq!(mux.write_packet(&mut ctx, &mut out, &pkt), Err(-22));
    assert_eq!(out.as_bytes(), &before[..]);
}

/// The `AVOutputFormat` registration fields and the `FF_OFMT_FLAG_*` values.
#[test]
fn astc_format_metadata() {
    assert_eq!(ASTC_MUXER_MIME_TYPE, "image/astc");
    assert_eq!(ASTC_MUXER_EXTENSIONS, "astc");
    assert_eq!(ASTC_MUXER_AUDIO_CODEC, AV_CODEC_ID_NONE);
    assert_eq!(ASTC_MUXER_VIDEO_CODEC, AV_CODEC_ID_ASTC);
    assert_eq!(ASTC_MUXER_SUBTITLE_CODEC, AV_CODEC_ID_NONE);
    assert_eq!(FF_OFMT_FLAG_MAX_ONE_OF_EACH, 1 << 2);
    assert_eq!(FF_OFMT_FLAG_ONLY_DEFAULT_CODECS, 1 << 3);
    assert_eq!(
        ASTC_MUXER_FLAGS_INTERNAL,
        FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
    );
    assert_eq!(ASTC_MUXER_FLAGS, AVFMT_NOTIMESTAMPS);
    assert_eq!(AVFMT_NOTIMESTAMPS, 0x0080);

    let mux = AstcMuxer::new();
    assert_eq!(mux.name(), "astc");
    assert_eq!(mux.long_name(), "ASTC (Adaptive Scalable Texture Compression)");
}
