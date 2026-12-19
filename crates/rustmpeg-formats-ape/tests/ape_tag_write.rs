//! Oracle differential for the APE tag *writer* (`ff_ape_write_tag` in
//! release/9.1 `libavformat/apetag.c`) and the minimal [`ApeMuxer`] path.
//!
//! Fixtures:
//! * `ape_tag_write/ffmpeg_meta.tta` is a real ffmpeg 9.1 remux
//!   (`ffmpeg -f lavfi -i sine=... -c:a tta -metadata title=Hello
//!   -metadata artist=World -metadata creation_time=2020-01-01T00:00:00Z`),
//!   so its trailing APEv2 tag is exactly what `ff_ape_write_tag` produced
//!   (including the canonicalised `creation_time` and the `encoder` entry).
//! * `fixtures/tag_hdr.ape` and `ape_tag_extra/tag_header.ape` are APE files
//!   with a header-bearing APEv2 tag.
//! * `ape_tag_extra/text_fields.ape` is `fixtures/new20.ape` plus a tag
//!   *without* an APEv2 header (the writer always emits one).
//!
//! Every ffprobe assertion is skipped when ffprobe 9.1 is not on PATH.

mod common;

use std::collections::BTreeMap;

use common::fixture_dir;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_ape::{ape_parse_tag, ape_write_tag, ApeDemuxer, ApeMuxer};
use rustmpeg_util::opt::{av_dict_set, AVDictionary};

const FFMETADATA_TTA: &[u8] = include_bytes!("ape_tag_write/ffmpeg_meta.tta");
/// `ffmpeg -i cover_png.ape -map 0:a -c:a tta -fflags +bitexact out.tta` with
/// the system FFmpeg 9.1: its trailing APEv2 tag is exactly what
/// `ff_ape_write_tag` emitted for the format metadata of `cover_png.ape`.
const FFMPEG_COVER_TTA: &[u8] = include_bytes!("ape_tag_write/ffmpeg_cover.tta");

fn extra_dir() -> std::path::PathBuf {
    fixture_dir().join("../ape_tag_extra")
}

fn extra_fixture(name: &str) -> Vec<u8> {
    let p = extra_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn dict_pairs(d: Option<&AVDictionary>) -> Vec<(String, String)> {
    d.map(|d| {
        d.entries()
            .iter()
            .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d = None;
    for (k, v) in pairs {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

/// Serialise `metadata` with our writer into a fresh buffer.
fn write_tag(metadata: Option<AVDictionary>) -> Vec<u8> {
    let mut ctx = AVFormatContext::new("out.ape");
    ctx.metadata = metadata;
    let mut io = MemoryIo::new_writable();
    ape_write_tag(&mut ctx, &mut io).expect("write tag");
    io.into_bytes()
}

fn system_tool(name: &str) -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os(name.to_uppercase()) {
        return Some(p);
    }
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(&exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return Some(c.into_os_string());
        }
    }
    None
}

/// `ffprobe -show_entries format_tags` on the given bytes, as a map.
fn ffprobe_tags(name: &str, data: &[u8]) -> Option<BTreeMap<String, String>> {
    let ffprobe = system_tool("ffprobe")?;
    let path = std::env::temp_dir().join(format!(
        "rustmpeg_ape_tagwrite_{name}_{}.ape",
        std::process::id()
    ));
    std::fs::write(&path, data).unwrap();
    let out = std::process::Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "format_tags",
            "-of",
            "default",
        ])
        .arg(&path)
        .output()
        .expect("run ffprobe");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{name}: ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut map = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some(rest) = line.strip_prefix("TAG:") {
            let (k, v) = rest.split_once('=').expect("TAG:key=value");
            map.insert(k.to_string(), v.to_string());
        }
    }
    Some(map)
}

fn map_of(pairs: &[(String, String)]) -> BTreeMap<String, String> {
    pairs.iter().cloned().collect()
}

#[test]
fn rewrite_of_ffmpeg_written_tag_is_byte_identical() {
    let mut io = MemoryIo::from_slice(FFMETADATA_TTA);
    let mut ctx = AVFormatContext::new("ffmpeg_meta.tta");
    let start = ape_parse_tag(&mut ctx, &mut io);
    assert!(start > 0, "fixture has an APEv2 tag");
    assert_eq!(&FFMETADATA_TTA[start as usize..][..8], b"APETAGEX");

    let parsed = dict_pairs(ctx.metadata.as_ref());
    assert_eq!(
        parsed,
        vec![
            ("title".to_string(), "Hello".to_string()),
            ("artist".to_string(), "World".to_string()),
            ("encoder".to_string(), "Lavf63.16.100".to_string()),
            (
                "creation_time".to_string(),
                "2020-01-01T00:00:00.000000Z".to_string()
            ),
        ],
        "parsed metadata order/content"
    );

    let written = write_tag(ctx.metadata.take());
    assert_eq!(
        written,
        FFMETADATA_TTA[start as usize..].to_vec(),
        "rewritten APE tag differs from ffmpeg 9.1"
    );

    if let Some(tags) = ffprobe_tags("tta_meta", FFMETADATA_TTA) {
        assert_eq!(tags, map_of(&parsed), "ffprobe reads the same fields");
    }
}

#[test]
fn rewrite_of_header_bearing_ape_tags_is_byte_identical() {
    // tag_header.ape = fixtures/new20.ape + an APEv2 tag with a header.
    let data = extra_fixture("tag_header.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("tag_header.ape");
    let start = ape_parse_tag(&mut ctx, &mut io);
    assert_eq!(start, 216);
    assert_eq!(
        dict_pairs(ctx.metadata.as_ref()),
        vec![("Title".to_string(), "Header Tag".to_string())]
    );
    assert_eq!(
        write_tag(ctx.metadata.take()),
        data[start as usize..].to_vec()
    );

    // fixtures/tag_hdr.ape has the same tag shape on a different audio base.
    let data = std::fs::read(fixture_dir().join("tag_hdr.ape")).unwrap();
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("tag_hdr.ape");
    let start = ape_parse_tag(&mut ctx, &mut io);
    assert_eq!(start, 216);
    assert_eq!(
        dict_pairs(ctx.metadata.as_ref()),
        vec![("Title".to_string(), "Test".to_string())]
    );
    assert_eq!(
        write_tag(ctx.metadata.take()),
        data[start as usize..].to_vec()
    );
}

#[test]
fn written_tag_reads_back_with_ffprobe() {
    let mut data = std::fs::read(fixture_dir().join("new20.ape")).unwrap();
    let metadata = dict(&[
        ("title", "Our Title"),
        ("artist", "Rust Artist"),
        ("creation_time", "2020-01-01T00:00:00Z"),
        ("títle", "non-ascii key is skipped"),
    ]);
    data.extend_from_slice(&write_tag(metadata));

    let Some(tags) = ffprobe_tags("our_written", &data) else {
        eprintln!("ffprobe not found; skipping read-back oracle");
        return;
    };
    assert_eq!(tags.get("title").map(String::as_str), Some("Our Title"));
    assert_eq!(tags.get("artist").map(String::as_str), Some("Rust Artist"));
    // ff_standardize_creation_time canonicalises the value before writing.
    assert_eq!(
        tags.get("creation_time").map(String::as_str),
        Some("2020-01-01T00:00:00.000000Z")
    );
    assert!(
        !tags.keys().any(|k| k.contains('í')),
        "non-ASCII key skipped"
    );
}

#[test]
fn muxer_passthrough_plus_tag_matches_ffmpeg_layout() {
    let base = std::fs::read(fixture_dir().join("new20.ape")).unwrap();
    let mut mux = ApeMuxer::new();
    let mut ctx = AVFormatContext::new("out.ape");
    ctx.metadata = dict(&[("Title", "Header Tag")]);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let pkt = rustmpeg_util::AVPacket::new(&base);
    mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), extra_fixture("tag_header.ape"));

    // No metadata -> trailer writes nothing (ff_ape_write_tag's `!count`).
    let mut ctx = AVFormatContext::new("out.ape");
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), base);
}

#[test]
fn headerless_tag_is_rewritten_in_canonical_header_form() {
    let data = extra_fixture("text_fields.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("text_fields.ape");
    let start = ape_parse_tag(&mut ctx, &mut io);
    assert_eq!(start, 216);
    let parsed = dict_pairs(ctx.metadata.as_ref());
    assert_eq!(
        parsed,
        vec![
            ("Artist".to_string(), "World".to_string()),
            ("Title".to_string(), "Bye".to_string()),
            ("Comment".to_string(), "tag test".to_string()),
        ]
    );

    // The fixture tag has no header; ff_ape_write_tag always emits one, so
    // the bytes differ but the fields must survive a parse round-trip.
    let written = write_tag(ctx.metadata.take());
    let mut again = AVFormatContext::new("again.ape");
    let mut wio = MemoryIo::from_slice(&written);
    let wstart = ape_parse_tag(&mut again, &mut wio);
    assert_eq!(wstart, 0, "header + items + footer starts at 0");
    assert_eq!(dict_pairs(again.metadata.as_ref()), parsed);

    let mut file = std::fs::read(fixture_dir().join("new20.ape")).unwrap();
    file.extend_from_slice(&written);
    if let Some(tags) = ffprobe_tags("canonical", &file) {
        assert_eq!(tags, map_of(&parsed));
    }
}

#[test]
fn writer_strlen_and_ascii_semantics() {
    // Values are C strings: bytes after the first NUL are not written.
    let tag = write_tag(dict(&[("title", "ab\0cd")]));
    // header(32) + item(4+4+6+2) + footer(32)
    assert_eq!(tag.len(), 32 + 16 + 32);
    assert!(tag.windows(2).any(|w| w == b"ab"));
    assert!(!tag.windows(4).any(|w| w == b"ab\0c"));

    // Empty dictionary (or only skipped keys) writes nothing.
    assert!(write_tag(None).is_empty());
    assert!(write_tag(dict(&[("títle", "x")])).is_empty());
}

/// Trailing APEv2 tag of a file (header included when the footer says so).
fn trailing_ape_tag(file: &[u8]) -> &[u8] {
    assert!(file.len() >= 32, "file holds a tag footer");
    let footer = &file[file.len() - 32..];
    assert_eq!(&footer[0..8], b"APETAGEX");
    let size = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(footer[20..24].try_into().unwrap());
    let header = if flags & (1 << 31) != 0 { 32 } else { 0 };
    &file[file.len() - size - header..]
}

#[test]
fn binary_tag_fields_are_not_reemitted_by_the_writer() {
    // cover_png.ape = new20.ape + APEv2 tag with one text item (Artist) and
    // one binary item (Cover Art (Front), a PNG). The binary item's filename
    // goes to stream 1 metadata and its payload to attached_pic.
    let data = extra_fixture("cover_png.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("cover_png.ape");
    let start = ape_parse_tag(&mut ctx, &mut io);
    assert!(start > 0);
    assert_eq!(
        dict_pairs(ctx.metadata.as_ref()),
        vec![("Artist".to_string(), "Someone".to_string())]
    );
    assert_eq!(ctx.streams.len(), 1, "picture stream created by the tag");
    assert_eq!(ctx.streams[0].metadata[0].0, "Cover Art (Front)");
    assert!(ctx.streams[0].attached_pic.is_some());

    // ff_ape_write_tag walks only format metadata, so the tag it writes is
    // the one ffmpeg 9.1's TTA muxer produced for the same file - text only.
    let written = write_tag(ctx.metadata.take());
    assert_eq!(written, trailing_ape_tag(FFMPEG_COVER_TTA));
    assert!(!written.windows(9).any(|w| w == b"cover.png"));
    assert!(!written.windows(8).any(|w| w == b"\x89PNG\r\n\x1a\n"));

    // attach_bin.ape has no format-level text item at all: the binary
    // attachment never reaches the writer, so nothing is written.
    let data = extra_fixture("attach_bin.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("attach_bin.ape");
    assert!(ape_parse_tag(&mut ctx, &mut io) > 0);
    assert!(ctx.metadata.is_none());
    assert!(write_tag(ctx.metadata.take()).is_empty());

    // Read-back oracle: the rewritten tag carries no picture stream.
    let mut file = std::fs::read(fixture_dir().join("new20.ape")).unwrap();
    file.extend_from_slice(&written);
    if let Some(tags) = ffprobe_tags("binary_dropped", &file) {
        assert_eq!(
            tags,
            BTreeMap::from([("Artist".to_string(), "Someone".to_string())])
        );
    }
}

#[test]
fn demuxer_tag_can_be_rewritten_through_the_muxer() {
    // Demux a tagged file, then feed the *audio* packets through the muxer
    // with the demuxed metadata: the tag comes back byte-identically.
    let data = extra_fixture("tag_header.ape");
    let mut demux = ApeDemuxer::new();
    let mut dctx = AVFormatContext::new("in.ape");
    let mut dio = MemoryIo::from_slice(&data);
    demux.read_header(&mut dctx, &mut dio).unwrap();
    let tag_start = demux.apetag_start();
    let metadata = dctx.metadata.clone();

    let mut mux = ApeMuxer::new();
    let mut mctx = AVFormatContext::new("out.ape");
    mctx.metadata = metadata;
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    // The fixture's single packet covers audio + tag; cut the tag off.
    let pkt = demux.read_packet(&mut dctx, &mut dio).unwrap();
    let audio = &pkt.data()[8..8 + (tag_start as usize - 108)];
    let apkt = rustmpeg_util::AVPacket::new(audio);
    mux.write_packet(&mut mctx, &mut out, &apkt).unwrap();
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    // The demuxer consumed the container header (descriptor, header block,
    // seek table) before the first frame; the muxer is a tag path, so the
    // caller keeps those bytes. Reassembled: identical to the fixture.
    let mut rebuilt = data[..108].to_vec();
    rebuilt.extend_from_slice(&out.into_bytes());
    assert_eq!(rebuilt, data);
}
