//! Differential oracle tests for `libavformat/img2enc.c` (FFmpeg release/9.1,
//! commit 08fe207) — the `image2` and `image2pipe` muxers.
//!
//! # Oracle
//!
//! * `tests/img2enc/query_codec_oracle.c` is the verbatim C `query_codec()`
//!   (with the `IMG_TAGS(TAG)` table from `libavformat/img2.c`) plus the
//!   integer math of `set_file_mtime()`, compiled with `gcc -O2 -fwrapv`.
//!   Its stdout is committed as `query_codec_oracle.expected` and replayed
//!   here line by line.
//! * `tests/img2enc/gen_fixtures.py` drives the system ffmpeg 9.1
//!   (`/usr/local/bin/ffmpeg`, version 08fe207) to write the exact bytes of
//!   the `image2` / `image2pipe` muxers for a fixed 4x2 rawvideo / gray
//!   input. The golden files under `fixtures/` are replayed bit-exactly
//!   against the Rust port.
//!
//! # Coverage
//!
//! * `query_codec`: every `IMG_TAGS` id × compliance {-1,0,1,2}, plus
//!   H264/GIF/FITS/AV1/NONE (the "anything can be stored" fallback).
//! * `set_file_mtime` integer math: 0, ±1, ±999999, ±1000000, ±1000001,
//!   ±1500000, ±123456789, INT64_MIN/MAX and ±1e12.
//! * `image2`: `%03d` pattern, `start_number`, `update`, `frame_pts`,
//!   `atomic_writing` (tmp + rename), RAWVIDEO split planes (`.y` →
//!   Y/U/V), and `update_filemtime` (creation_time + pts offset, real
//!   file mtimes).
//! * `image2pipe`: rawvideo passthrough and the nested `fits` sub-muxer.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FITS, AV_CODEC_ID_RAWVIDEO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_formats_raw::img2enc::{
    Image2Muxer, Image2PipeMuxer, MemImg2Io, VideoMuxData, query_codec, split_ts_us,
};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};
use rustmpeg_util::{AVPacket, AVRational};

/// The compiled-C transcript (`qc` / `ts` records).
const ORACLE: &str = include_str!("img2enc/query_codec_oracle.expected");

/// Fixture directory, relative to the crate manifest.
const FIXTURES: &str = "tests/img2enc/fixtures";

/// Number of `qc` records in the transcript (51 ids × 4 compliances).
const QC_CASES: usize = 204;
/// Number of `ts` records in the transcript.
const TS_CASES: usize = 19;

fn fixture(rel: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURES)
            .join(rel),
    )
    .unwrap_or_else(|e| panic!("fixture {rel}: {e}"))
}

/// A unique temporary directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rustmpeg-img2enc-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap_or_else(|e| panic!("create {:?}: {e}", path));
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Build the `AVFormatContext` the fixtures were muxed with: one video
/// stream, 4x2, time_base 1/25 (the rawvideo demuxer default).
fn video_ctx(url: &str, codec_id: i32, format: i32) -> AVFormatContext {
    let mut ctx = AVFormatContext::new(url);
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = codec_id;
    st.codecpar.format = format;
    st.codecpar.width = 4;
    st.codecpar.height = 2;
    st.time_base = AVRational::new(1, 25);
    ctx
}

/// Split `data` into `chunk`-byte packets.
fn packets(data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    data.chunks(chunk).map(<[u8]>::to_vec).collect()
}

/// Run the `image2` muxer over `frames` with an in-memory IO backend.
fn write_image2(
    url: &str,
    codec_id: i32,
    format: i32,
    frames: &[Vec<u8>],
    pts: &[i64],
    configure: impl FnOnce(&mut VideoMuxData),
) -> MemImg2Io {
    let (mut mux, io) = Image2Muxer::with_mem_io();
    configure(&mut mux.data);
    let ctx = video_ctx(url, codec_id, format);
    mux.write_header(&ctx)
        .unwrap_or_else(|e| panic!("write_header: {e}"));
    for (i, frame) in frames.iter().enumerate() {
        let mut pkt = AVPacket::new(frame);
        pkt.pts = pts[i];
        mux.write_packet(&ctx, &pkt)
            .unwrap_or_else(|e| panic!("write_packet {i}: {e}"));
    }
    io
}

/// Expected file map from `(output name, golden path)` pairs.
fn golden_map(pairs: &[(&str, &str)]) -> HashMap<String, Vec<u8>> {
    pairs
        .iter()
        .map(|(name, path)| (name.to_string(), fixture(path)))
        .collect()
}

fn assert_map(io: &MemImg2Io, expected: HashMap<String, Vec<u8>>) {
    let files = io.files();
    let files = files.borrow();
    assert_eq!(&*files, &expected, "file map mismatch");
}

/// Replay the verbatim-C `query_codec` transcript.
#[test]
fn oracle_query_codec_matches_c() {
    let mut n = 0usize;
    for (lineno, line) in ORACLE.lines().enumerate() {
        let fields: Vec<&str> = line.split(' ').collect();
        if fields[0] != "qc" {
            continue;
        }
        assert_eq!(fields.len(), 4, "line {lineno}: {line:?}");
        let id: i32 = fields[1]
            .parse()
            .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
        let compliance: i32 = fields[2]
            .parse()
            .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
        let expected: i32 = fields[3]
            .parse()
            .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
        assert_eq!(
            query_codec(id, compliance),
            expected,
            "query_codec({id}, {compliance})"
        );
        n += 1;
    }
    assert_eq!(n, QC_CASES, "qc record count");
}

/// Replay the verbatim-C `set_file_mtime` integer-math transcript.
#[test]
fn oracle_split_ts_us_matches_c() {
    let mut n = 0usize;
    for (lineno, line) in ORACLE.lines().enumerate() {
        let fields: Vec<&str> = line.split(' ').collect();
        if fields[0] != "ts" {
            continue;
        }
        assert_eq!(fields.len(), 4, "line {lineno}: {line:?}");
        let ts: i64 = fields[1]
            .parse()
            .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
        let sec: i64 = fields[2]
            .parse()
            .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
        let usec: i64 = fields[3]
            .parse()
            .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
        assert_eq!(split_ts_us(ts), (sec, usec), "split_ts_us({ts})");
        n += 1;
    }
    assert_eq!(n, TS_CASES, "ts record count");
}

/// `image2` with a `%03d` pattern: out001.ppm .. out003.ppm.
#[test]
fn oracle_image2_pattern() {
    let frames = packets(&fixture("input.rgb"), 24);
    let io = write_image2(
        "out%03d.ppm",
        AV_CODEC_ID_RAWVIDEO,
        AV_PIX_FMT_RGB24,
        &frames,
        &[0, 1, 2],
        |_| {},
    );
    assert_map(
        &io,
        golden_map(&[
            ("out001.ppm", "pattern/out001.ppm"),
            ("out002.ppm", "pattern/out002.ppm"),
            ("out003.ppm", "pattern/out003.ppm"),
        ]),
    );
}

/// `image2 -start_number 5`: sn005.ppm .. sn007.ppm.
#[test]
fn oracle_image2_start_number() {
    let frames = packets(&fixture("input.rgb"), 24);
    let io = write_image2(
        "sn%03d.ppm",
        AV_CODEC_ID_RAWVIDEO,
        AV_PIX_FMT_RGB24,
        &frames,
        &[0, 1, 2],
        |data| data.start_img_number = 5,
    );
    assert_map(
        &io,
        golden_map(&[
            ("sn005.ppm", "start_number/sn005.ppm"),
            ("sn006.ppm", "start_number/sn006.ppm"),
            ("sn007.ppm", "start_number/sn007.ppm"),
        ]),
    );
}

/// `image2 -update 1`: the single file ends up with the last frame.
#[test]
fn oracle_image2_update() {
    let frames = packets(&fixture("input.rgb"), 24);
    let io = write_image2(
        "upd.ppm",
        AV_CODEC_ID_RAWVIDEO,
        AV_PIX_FMT_RGB24,
        &frames,
        &[0, 1, 2],
        |data| data.update = 1,
    );
    assert_map(&io, golden_map(&[("upd.ppm", "update/upd.ppm")]));
}

/// `image2 -frame_pts 1`: pt000.ppm .. pt002.ppm from pkt->pts.
#[test]
fn oracle_image2_frame_pts() {
    let frames = packets(&fixture("input.rgb"), 24);
    let io = write_image2(
        "pt%03d.ppm",
        AV_CODEC_ID_RAWVIDEO,
        AV_PIX_FMT_RGB24,
        &frames,
        &[0, 1, 2],
        |data| data.frame_pts = 1,
    );
    assert_map(
        &io,
        golden_map(&[
            ("pt000.ppm", "frame_pts/pt000.ppm"),
            ("pt001.ppm", "frame_pts/pt001.ppm"),
            ("pt002.ppm", "frame_pts/pt002.ppm"),
        ]),
    );
}

/// `image2 -atomic_writing 1`: write `*.tmp` then rename onto the target.
#[test]
fn oracle_image2_atomic_writing() {
    let frames = packets(&fixture("input.rgb"), 24);
    let io = write_image2(
        "at%03d.ppm",
        AV_CODEC_ID_RAWVIDEO,
        AV_PIX_FMT_RGB24,
        &frames,
        &[0, 1, 2],
        |data| data.use_rename = 1,
    );
    assert_map(
        &io,
        golden_map(&[
            ("at001.ppm", "atomic/at001.ppm"),
            ("at002.ppm", "atomic/at002.ppm"),
            ("at003.ppm", "atomic/at003.ppm"),
        ]),
    );
}

/// RAWVIDEO `.y` URL: `write_header` auto-enables split planes and each
/// frame is written as Y / U / V files.
#[test]
fn oracle_image2_split_planes() {
    let frames = packets(&fixture("input.yuv"), 12);
    let (mut mux, io) = Image2Muxer::with_mem_io();
    let ctx = video_ctx("out%03d.y", AV_CODEC_ID_RAWVIDEO, AV_PIX_FMT_YUV420P);
    mux.write_header(&ctx).unwrap();
    assert_eq!(mux.data.split_planes, 1, "split_planes auto-enabled");
    for (i, frame) in frames.iter().enumerate() {
        let mut pkt = AVPacket::new(frame);
        pkt.pts = i as i64;
        mux.write_packet(&ctx, &pkt).unwrap();
    }
    let mut pairs = Vec::new();
    for n in 1..=3 {
        pairs.push((format!("out{n:03}.y"), format!("split/out{n:03}.y")));
        pairs.push((format!("out{n:03}.U"), format!("split/out{n:03}.U")));
        pairs.push((format!("out{n:03}.V"), format!("split/out{n:03}.V")));
    }
    let expected: HashMap<String, Vec<u8>> = pairs
        .iter()
        .map(|(name, path)| (name.clone(), fixture(path)))
        .collect();
    assert_map(&io, expected);
}

/// `image2pipe` rawvideo passthrough: the packets are concatenated verbatim.
#[test]
fn oracle_image2pipe_passthrough() {
    let frames = packets(&fixture("input.rgb"), 24);
    let ctx = video_ctx("pipe:", AV_CODEC_ID_RAWVIDEO, AV_PIX_FMT_RGB24);
    let mut mux = Image2PipeMuxer::new();
    mux.write_header(&ctx).unwrap();
    let mut out = MemoryIo::new_writable();
    for (i, frame) in frames.iter().enumerate() {
        let mut pkt = AVPacket::new(frame);
        pkt.pts = i as i64;
        mux.write_packet(&ctx, &mut out, &pkt).unwrap();
    }
    assert_eq!(out.into_bytes(), fixture("pipe/pipe.bin"));
}

/// `image2pipe` with a FITS stream: every packet goes through the nested
/// `fits` sub-muxer (2880-byte header + 2880-byte payload per frame).
#[test]
fn oracle_image2pipe_fits_nested() {
    let frames = packets(&fixture("fits.packets"), 2880);
    let ctx = video_ctx("pipe:", AV_CODEC_ID_FITS, AV_PIX_FMT_GRAY8);
    let mut mux = Image2PipeMuxer::new();
    mux.write_header(&ctx).unwrap();
    let mut out = MemoryIo::new_writable();
    for (i, frame) in frames.iter().enumerate() {
        let mut pkt = AVPacket::new(frame);
        pkt.pts = i as i64;
        mux.write_packet(&ctx, &mut out, &pkt).unwrap();
    }
    assert_eq!(out.into_bytes(), fixture("fits_pipe/fits_pipe.bin"));
}

/// `image2 -update_filemtime 1 -metadata creation_time=...`: file content
/// is the frame, and atime/mtime are creation_ts + pts * 40ms.
#[test]
fn oracle_image2_update_filemtime() {
    let dir = TempDir::new("update_filemtime");
    let url = dir.path().join("um%03d.ppm").to_string_lossy().into_owned();
    let mut mux = Image2Muxer::new();
    mux.data.update_filemtime = 1;
    let mut ctx = video_ctx(&url, AV_CODEC_ID_RAWVIDEO, AV_PIX_FMT_RGB24);
    av_dict_set(
        &mut ctx.metadata,
        Some("creation_time"),
        Some("2020-01-02T03:04:05Z"),
        0,
    );
    mux.write_header(&ctx).unwrap();

    let frames = packets(&fixture("input.rgb"), 24);
    for (i, frame) in frames.iter().enumerate() {
        let mut pkt = AVPacket::new(frame);
        pkt.pts = i as i64;
        mux.write_packet(&ctx, &pkt).unwrap();
    }

    for (i, frame) in frames.iter().enumerate() {
        let name = format!("um{:03}.ppm", i + 1);
        let path = dir.path().join(&name);
        assert_eq!(
            fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}")),
            *frame,
            "content {name}"
        );
        let expected =
            UNIX_EPOCH + Duration::new(1_577_934_245, 0) + Duration::from_micros(40_000 * i as u64);
        let modified = fs::metadata(&path)
            .unwrap_or_else(|e| panic!("{path:?}: {e}"))
            .modified()
            .unwrap();
        assert_eq!(modified, expected, "mtime {name}");
    }
}
