//! Differential oracle test for the `concat` / `concatf` URL protocols
//! (`libavformat/concat.c`, FFmpeg release/9.1), ported in
//! `rustmpeg_formats_raw::concat`.
//!
//! The Rust side drives [`ConcatContext`] over `mem:` URLs (the Rust-side
//! in-memory protocol); the oracle side runs the real ffprobe 9.1 (Gyan
//! full build) over `concat:` / `concatf:` *file* URLs with the `rawvideo`
//! demuxer forced (`-f rawvideo -pixel_format gray -video_size 4x1`), so
//! every 4-byte frame is exactly one packet. ffprobe's per-packet `pos`,
//! `size` and `data_hash=MD5:...`, the `format.size` (which comes from the
//! protocol's `AVSEEK_SIZE` seek) and `-read_intervals` seek results are
//! compared against the same packetization computed from the bytes the Rust
//! protocol produced — a true differential oracle: if the Rust concat
//! protocol returns the wrong bytes, sizes or seek positions, the hashes
//! diverge.
//!
//! Fixtures are embedded as hex below (`RUSTMPEG-CONCAT-SEG0-`,
//! `RUSTMPEG-CONCAT-SEG1-`, `TAIL-SEG2`; 21 + 21 + 9 = 51 bytes, so the
//! rawvideo packetization is twelve 4-byte packets plus one 3-byte tail).
//!
//! The ffprobe binary is located by walking `PATH` at test time; binaries
//! whose `-version` mentions "rustmpeg" are skipped. When no ffprobe is
//! found the ffprobe half is skipped (the Rust-internal assertions still
//! run).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustmpeg_format_core::avio::AVIO_FLAG_READ;
use rustmpeg_format_core::aviobuf::{SEEK_END, SEEK_SET};
use rustmpeg_format_core::url::{MEM_PROTOCOL, UrlProtocolRegistry};
use rustmpeg_formats_raw::concat::{
    ConcatContext, concat_close, concat_open, concat_read, concat_seek, concatf_open,
};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::AVERROR_EOF;

/// Fixture segment 0: `RUSTMPEG-CONCAT-SEG0-` (21 bytes).
const SEG0_HEX: &str = "525553544d5045472d434f4e4341542d534547302d";
/// Fixture segment 1: `RUSTMPEG-CONCAT-SEG1-` (21 bytes).
const SEG1_HEX: &str = "525553544d5045472d434f4e4341542d534547312d";
/// Fixture segment 2: `TAIL-SEG2` (9 bytes).
const SEG2_HEX: &str = "5441494c2d53454732";

/// rawvideo demuxer frame size used for the oracle (one frame = one
/// packet).
const FRAME: usize = 4;

fn from_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in 0..s.len() / 2 {
        out.push(u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap());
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

fn md5_hex(data: &[u8]) -> String {
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn mem_url(data: &[u8]) -> String {
    format!("mem:{}", hex(data))
}

/// Walk `PATH` for `ffprobe`, skipping rustmpeg shadow builds (whose
/// `-version` mentions "rustmpeg").
fn find_ffprobe() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(name);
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
    }
    None
}

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A fresh temp directory (removed on drop).
struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let base = std::env::var_os("TEMP")
            .or_else(|| std::env::var_os("TMP"))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "rustmpeg_concat_{}_{}_{}",
            tag,
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One ffprobe packet (`-show_entries packet=pos,size,data_hash`).
#[derive(Debug, Default, PartialEq)]
struct Packet {
    pos: i64,
    size: usize,
    hash: Option<String>,
}

/// Parse `key=value` ffprobe output (no section markers with
/// `-of default=noprint_wrappers=1`).
fn parse_packets(text: &str) -> Vec<Packet> {
    let mut packets: Vec<Packet> = Vec::new();
    let mut cur = Packet::default();
    let mut started = false;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k {
            "size" => {
                if started {
                    packets.push(std::mem::take(&mut cur));
                }
                cur = Packet::default();
                cur.size = v.parse().unwrap();
                started = true;
            }
            "pos" => cur.pos = v.parse().unwrap(),
            "data_hash" => cur.hash = Some(v.to_string()),
            _ => {}
        }
    }
    if started {
        packets.push(cur);
    }
    packets
}

/// Parse `-show_entries format=size` output.
fn parse_format_size(text: &str) -> i64 {
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("size=") {
            return v.parse().unwrap();
        }
    }
    panic!("no size= line in ffprobe output: {text}");
}

/// The packetization the rawvideo demuxer produces for `data`: one packet
/// per [`FRAME`] bytes (the last one short), at absolute positions
/// `base + i * FRAME`.
fn expected_packets(data: &[u8], base: i64) -> Vec<Packet> {
    let mut packets = Vec::new();
    for (i, chunk) in data.chunks(FRAME).enumerate() {
        packets.push(Packet {
            pos: base + (i * FRAME) as i64,
            size: chunk.len(),
            hash: Some(format!("MD5:{}", md5_hex(chunk))),
        });
    }
    packets
}

fn mem_registry() -> UrlProtocolRegistry {
    let mut r = UrlProtocolRegistry::new();
    r.register(&MEM_PROTOCOL);
    r
}

/// Registry with the built-in `file` and `mem` protocols (for the `file:`
/// node test).
fn default_registry() -> UrlProtocolRegistry {
    UrlProtocolRegistry::with_default_protocols()
}

/// Read the whole concat stream in 5-byte chunks (exercises cross-node
/// reads) and return the bytes.
fn rust_read_all(ctx: &mut ConcatContext) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 5];
    loop {
        let n = concat_read(ctx, &mut buf);
        if n == AVERROR_EOF {
            break;
        }
        assert!(n > 0, "concat_read error {n}");
        out.extend_from_slice(&buf[..n as usize]);
    }
    out
}

/// Run ffprobe with the rawvideo demuxer forced and the given extra
/// arguments, returning stdout.
fn ffprobe_run(ffprobe: &Path, url: &str, extra: &[&str]) -> String {
    let mut cmd = Command::new(ffprobe);
    cmd.args([
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "gray",
        "-video_size",
        "4x1",
    ]);
    cmd.args(extra);
    cmd.args(["-of", "default=noprint_wrappers=1"]);
    cmd.arg(url);
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run ffprobe: {e}"));
    assert!(
        out.status.success(),
        "ffprobe {url} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The three fixture segments.
fn fixtures() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let seg0 = from_hex(SEG0_HEX);
    let seg1 = from_hex(SEG1_HEX);
    let seg2 = from_hex(SEG2_HEX);
    let expected: Vec<u8> = [seg0.as_slice(), seg1.as_slice(), seg2.as_slice()].concat();
    (seg0, seg1, seg2, expected)
}

/// Write the fixture segments to `dir` and return their paths.
fn write_segments(dir: &Path, seg0: &[u8], seg1: &[u8], seg2: &[u8]) -> (PathBuf, PathBuf, PathBuf) {
    let f0 = dir.join("seg0.bin");
    let f1 = dir.join("seg1.bin");
    let f2 = dir.join("seg2.bin");
    std::fs::write(&f0, seg0).unwrap();
    std::fs::write(&f1, seg1).unwrap();
    std::fs::write(&f2, seg2).unwrap();
    (f0, f1, f2)
}

#[test]
fn concat_protocol_oracle() {
    let (seg0, seg1, seg2, expected) = fixtures();
    let total = expected.len() as i64;

    // ---- Rust side: concat over mem: URLs
    let url = format!(
        "concat:{}|{}|{}",
        mem_url(&seg0),
        mem_url(&seg1),
        mem_url(&seg2)
    );
    let mut ctx = concat_open(&url, AVIO_FLAG_READ, Some("concat,mem"), None, &mem_registry())
        .unwrap_or_else(|e| panic!("concat_open: {e}"));
    assert_eq!(ctx.length(), 3);
    assert_eq!(ctx.total_size(), total);
    assert_eq!(ctx.current(), 0);
    let got = rust_read_all(&mut ctx);
    assert_eq!(got, expected, "Rust concat bytes");
    assert_eq!(ctx.current(), 2);
    // EOF is sticky
    let mut buf = [0u8; 8];
    assert_eq!(concat_read(&mut ctx, &mut buf), AVERROR_EOF);

    // seek sweep: node boundaries +/- 1, inside nodes, past the end
    for &pos in &[0i64, 1, 20, 21, 22, 41, 42, 43, 50, 51, 100] {
        let mut ctx = concat_open(
            &url,
            AVIO_FLAG_READ,
            Some("concat,mem"),
            None,
            &mem_registry(),
        )
        .unwrap();
        let r = concat_seek(&mut ctx, pos, SEEK_SET);
        assert_eq!(r, pos, "SEEK_SET {pos}");
        let got = rust_read_all(&mut ctx);
        let start = (pos as usize).min(expected.len());
        assert_eq!(got, &expected[start..], "bytes after SEEK_SET {pos}");
    }
    // SEEK_END sweep (relative to the concatenated end)
    for &back in &[-1i64, -20, -21, -22, -42, -51] {
        let mut ctx = concat_open(
            &url,
            AVIO_FLAG_READ,
            Some("concat,mem"),
            None,
            &mem_registry(),
        )
        .unwrap();
        let r = concat_seek(&mut ctx, back, SEEK_END);
        assert_eq!(r, total + back, "SEEK_END {back}");
        let got = rust_read_all(&mut ctx);
        let start = (total + back) as usize;
        assert_eq!(got, &expected[start..], "bytes after SEEK_END {back}");
    }
    // before the beginning: the first node's seek fails
    let mut ctx = concat_open(&url, AVIO_FLAG_READ, Some("concat,mem"), None, &mem_registry())
        .unwrap();
    assert_eq!(
        concat_seek(&mut ctx, -52, SEEK_END),
        i64::from(rustmpeg_util::averror(22)),
        "SEEK_END before start"
    );
    assert_eq!(concat_close(&mut ctx), 0);

    // ---- Rust side: the same concat over real file: URLs
    let dir = TmpDir::new("concat");
    let (f0, f1, f2) = write_segments(&dir.0, &seg0, &seg1, &seg2);
    let furl = format!("concat:{}|{}|{}", f0.display(), f1.display(), f2.display());
    let mut ctx = concat_open(&furl, AVIO_FLAG_READ, Some("concat,file"), None, &default_registry())
        .unwrap_or_else(|e| panic!("concat_open file: {e}"));
    assert_eq!(ctx.total_size(), total);
    let got = rust_read_all(&mut ctx);
    assert_eq!(got, expected, "Rust concat file: bytes");
    assert_eq!(concat_seek(&mut ctx, 20, SEEK_SET), 20);
    let mut buf = [0u8; 8];
    assert_eq!(concat_read(&mut ctx, &mut buf), 8);
    assert_eq!(&buf, &expected[20..28]);
    assert_eq!(concat_close(&mut ctx), 0);

    // ---- ffprobe oracle
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let packets = parse_packets(&ffprobe_run(
        &ffprobe,
        &furl,
        &[
            "-show_packets",
            "-show_entries",
            "packet=pos,size,data_hash",
            "-show_data_hash",
            "md5",
        ],
    ));
    // differential: the expected packetization is computed from the bytes
    // the Rust protocol produced
    assert_eq!(packets, expected_packets(&got, 0), "ffprobe packets");

    let size = parse_format_size(&ffprobe_run(
        &ffprobe,
        &furl,
        &["-show_entries", "format=size"],
    ));
    assert_eq!(size, total, "ffprobe format size");
    assert_eq!(size, ctx.total_size(), "format size vs Rust total_size");
}

#[test]
fn concatf_protocol_oracle() {
    let (seg0, seg1, seg2, expected) = fixtures();
    let total = expected.len() as i64;

    // ---- Rust side: the list file is a mem: URL listing mem: node URLs
    let list = format!(
        "mem:{}\nmem:{}\nmem:{}\n",
        hex(&seg0),
        hex(&seg1),
        hex(&seg2)
    );
    let url = format!("concatf:mem:{}", hex(list.as_bytes()));
    let mut ctx = concatf_open(&url, AVIO_FLAG_READ, Some("concatf,mem"), None, &mem_registry())
        .unwrap_or_else(|e| panic!("concatf_open: {e}"));
    assert_eq!(ctx.length(), 3);
    assert_eq!(ctx.total_size(), total);
    let got = rust_read_all(&mut ctx);
    assert_eq!(got, expected, "Rust concatf bytes");
    assert_eq!(concat_close(&mut ctx), 0);

    // ---- ffprobe oracle: a real list file (forward slashes: av_get_token
    // treats backslashes as escapes)
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let dir = TmpDir::new("concatf");
    // the list references the segments by path; the returned PathBufs are
    // not needed here
    write_segments(&dir.0, &seg0, &seg1, &seg2);
    let fdir = dir.0.to_string_lossy().replace('\\', "/");
    let list_text = format!("{fdir}/seg0.bin\n{fdir}/seg1.bin\n{fdir}/seg2.bin\n");
    let list_path = dir.0.join("list.txt");
    std::fs::write(&list_path, list_text.as_bytes()).unwrap();
    let furl = format!("concatf:{}", list_path.display());

    let packets = parse_packets(&ffprobe_run(
        &ffprobe,
        &furl,
        &[
            "-show_packets",
            "-show_entries",
            "packet=pos,size,data_hash",
            "-show_data_hash",
            "md5",
        ],
    ));
    assert_eq!(packets, expected_packets(&got, 0), "ffprobe concatf packets");

    let size = parse_format_size(&ffprobe_run(
        &ffprobe,
        &furl,
        &["-show_entries", "format=size"],
    ));
    assert_eq!(size, total, "ffprobe concatf format size");

    // the list is also seekable
    let packets = parse_packets(&ffprobe_run(
        &ffprobe,
        &furl,
        &[
            "-read_intervals",
            "0.2%0.28",
            "-show_packets",
            "-show_entries",
            "packet=pos,size,data_hash",
            "-show_data_hash",
            "md5",
        ],
    ));
    let mut ctx = concatf_open(
        &url,
        AVIO_FLAG_READ,
        Some("concatf,mem"),
        None,
        &mem_registry(),
    )
    .unwrap();
    assert_eq!(concat_seek(&mut ctx, 20, SEEK_SET), 20);
    let mut seeked = Vec::new();
    let mut buf = [0u8; FRAME];
    for _ in 0..2 {
        let n = concat_read(&mut ctx, &mut buf);
        assert_eq!(n, FRAME as i32);
        seeked.extend_from_slice(&buf);
    }
    assert_eq!(packets, expected_packets(&seeked, 20), "ffprobe concatf seek");
}

#[test]
fn concat_seek_oracle() {
    let (seg0, seg1, seg2, expected) = fixtures();
    let url = format!(
        "concat:{}|{}|{}",
        mem_url(&seg0),
        mem_url(&seg1),
        mem_url(&seg2)
    );

    // ---- Rust side: seek to byte 20 (frame 5 at the rawvideo default
    // 25 fps) and read two frames. Byte 20 is the last byte of seg0 (21
    // bytes), so the seek lands in node 0 and the first frame read spans
    // the seg0/seg1 boundary.
    let mut ctx = concat_open(&url, AVIO_FLAG_READ, Some("concat,mem"), None, &mem_registry())
        .unwrap();
    assert_eq!(concat_seek(&mut ctx, 20, SEEK_SET), 20);
    assert_eq!(ctx.current(), 0);
    let mut got = Vec::new();
    let mut buf = [0u8; FRAME];
    for _ in 0..2 {
        let n = concat_read(&mut ctx, &mut buf);
        assert_eq!(n, FRAME as i32);
        got.extend_from_slice(&buf);
    }
    assert_eq!(got, &expected[20..28]);
    assert_eq!(ctx.current(), 1);
    assert_eq!(concat_close(&mut ctx), 0);

    // ---- ffprobe oracle: -read_intervals 0.2%0.28 (frames 5..7)
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let dir = TmpDir::new("concat_seek");
    let (f0, f1, f2) = write_segments(&dir.0, &seg0, &seg1, &seg2);
    let furl = format!("concat:{}|{}|{}", f0.display(), f1.display(), f2.display());
    let packets = parse_packets(&ffprobe_run(
        &ffprobe,
        &furl,
        &[
            "-read_intervals",
            "0.2%0.28",
            "-show_packets",
            "-show_entries",
            "packet=pos,size,data_hash",
            "-show_data_hash",
            "md5",
        ],
    ));
    assert_eq!(
        packets,
        expected_packets(&got, 20),
        "ffprobe -read_intervals seek vs Rust concat_seek"
    );
}
