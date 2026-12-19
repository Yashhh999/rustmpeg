//! Oracle differential for the WavPack metadata extension (release/9.1
//! `wvdec.c`/`wvenc.c` APEv2 + ID3v1 paths).
//!
//! Fixtures:
//! * `ape_tag/wv_*_tagged.wv` are real ffmpeg 9.1 remuxes
//!   (`ffmpeg -i in.wv -c copy -metadata ... -fflags +bitexact -f wv out.wv`)
//!   so the trailing APEv2 tag is exactly what `ff_ape_write_tag` produced.
//! * `id3v1/wv_mono16_id3v1.wv` is `wv_mono16.wv` plus a handcrafted 128-byte
//!   ID3v1 tag; `id3v1/wv_mono16_id3v1_then_ape.wv` puts the APEv2 tag after
//!   it to exercise the "ID3v1 only when APE produced no metadata" fallback.
//!
//! Every metadata assertion is cross-checked against `ffprobe 9.1` when it is
//! on PATH.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_wavpack::{apetag, WavpackDemuxer, WavpackMuxer};
use rustmpeg_util::opt::{av_dict_count, AVDictionary};
use rustmpeg_util::{AVPacket, AVERROR_EOF};
use std::process::Command;

const TAGGED_MONO16: &[u8] = include_bytes!("ape_tag/wv_mono16_tagged.wv");
const TAGGED_STEREO24: &[u8] = include_bytes!("ape_tag/wv_stereo24_tagged.wv");
const ID3V1: &[u8] = include_bytes!("id3v1/wv_mono16_id3v1.wv");
const ID3V1_THEN_APE: &[u8] = include_bytes!("id3v1/wv_mono16_id3v1_then_ape.wv");
const UNTAGGED: &[u8] = include_bytes!("data/wv_mono16.wv");

fn system_tool(name: &str) -> std::ffi::OsString {
    if let Some(p) = std::env::var_os(name.to_uppercase()) {
        return p;
    }
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(&exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if !in_target && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system {name} not found on PATH");
}

/// `ffprobe -show_entries format_tags` for the given embedded bytes.
fn ffprobe_tags(name: &str, data: &[u8]) -> Vec<(String, String)> {
    let path = std::env::temp_dir().join(format!(
        "rustmpeg_wv_extra_{name}_{}.wv",
        std::process::id()
    ));
    std::fs::write(&path, data).unwrap();
    let out = Command::new(system_tool("ffprobe"))
        .args(["-v", "error", "-show_entries", "format_tags", "-of", "default"])
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.strip_prefix("TAG:"))
        .map(|l| {
            let (k, v) = l.split_once('=').unwrap();
            (k.to_string(), v.to_string())
        })
        .collect()
}

fn dict_pairs(d: &Option<AVDictionary>) -> Vec<(String, String)> {
    d.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

fn demux_header(data: &[u8]) -> (WavpackDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = WavpackDemuxer::new();
    let mut ctx = AVFormatContext::new("in.wv");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    (demux, ctx, io)
}

/// Demux every packet, mux them with the demuxed metadata, and apply the
/// trailer sample-count patch (the caller-applied seek-back in this port).
fn remux(data: &[u8]) -> Vec<u8> {
    let (mut demux, mut dctx, mut io) = demux_header(data);
    let mut mux = WavpackMuxer::new();
    let mut mctx = AVFormatContext::new("out.wv");
    mctx.streams = dctx.streams.clone();
    mctx.metadata = dctx.metadata.clone();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) => mux.write_packet(&mut mctx, &mut out, &p).unwrap(),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_samples(&mut bytes);
    bytes
}

fn collect_packets(data: &[u8]) -> (Vec<AVPacket>, i64) {
    let (mut demux, mut ctx, mut io) = demux_header(data);
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    (pkts, demux.apetag_start())
}

#[test]
fn ape_tag_parse_matches_ffprobe() {
    for (name, data) in [("mono16", TAGGED_MONO16), ("stereo24", TAGGED_STEREO24)] {
        let (_, ctx, _) = demux_header(data);
        assert_eq!(dict_pairs(&ctx.metadata), ffprobe_tags(name, data), "{name}");
    }
    // The APE text fields of the mono fixture, in tag order.
    let (_, ctx, _) = demux_header(TAGGED_MONO16);
    assert_eq!(
        dict_pairs(&ctx.metadata),
        vec![
            ("title".to_string(), "Hello".to_string()),
            ("artist".to_string(), "World".to_string()),
            (
                "creation_time".to_string(),
                "2020-01-01T00:00:00.000000Z".to_string()
            ),
        ]
    );
}

#[test]
fn ape_tag_write_is_byte_identical() {
    for (name, data) in [("mono16", TAGGED_MONO16), ("stereo24", TAGGED_STEREO24)] {
        let mut md = None;
        let start = apetag::ape_parse_tag(data, &mut md);
        assert!(start > 0, "{name}: no tag found");
        assert!(av_dict_count(md.as_ref()) > 0);
        let written = apetag::ape_write_tag(&mut md);
        assert_eq!(
            written,
            data[start as usize..].to_vec(),
            "{name}: rewritten APE tag differs from ffmpeg 9.1"
        );
    }
}

#[test]
fn ape_remux_is_byte_identical() {
    assert_eq!(remux(TAGGED_MONO16), TAGGED_MONO16);
    assert_eq!(remux(TAGGED_STEREO24), TAGGED_STEREO24);
}

#[test]
fn untagged_remux_is_unchanged_and_writes_no_tag() {
    // Empty metadata -> write_trailer appends nothing; the trailer patch
    // restores the already-correct total-samples field.
    assert_eq!(remux(UNTAGGED), UNTAGGED);
    let (_, ctx, _) = demux_header(UNTAGGED);
    assert_eq!(av_dict_count(ctx.metadata.as_ref()), 0);
}

#[test]
fn ape_tag_bounds_the_audio_packets() {
    let (pkts, apetag_start) = collect_packets(TAGGED_STEREO24);
    assert!(apetag_start > 0);
    let mut md = None;
    assert_eq!(apetag_start, apetag::ape_parse_tag(TAGGED_STEREO24, &mut md));
    let mut audio = Vec::new();
    for p in &pkts {
        assert!(p.pos < apetag_start, "packet at {} crosses the tag", p.pos);
        audio.extend_from_slice(p.data());
    }
    assert_eq!(audio, TAGGED_STEREO24[..apetag_start as usize]);
    // No APE bytes leak into the last packet.
    assert!(!pkts.iter().any(|p| p.data().windows(8).any(|w| w == b"APETAGEX")));
}

#[test]
fn id3v1_parse_matches_ffprobe() {
    let (_, ctx, _) = demux_header(ID3V1);
    let ours = dict_pairs(&ctx.metadata);
    assert_eq!(ours, ffprobe_tags("id3v1", ID3V1));
    assert_eq!(
        ours,
        vec![
            ("title".to_string(), "Test Title".to_string()),
            ("artist".to_string(), "Test Artist".to_string()),
            ("album".to_string(), "Test Album".to_string()),
            ("date".to_string(), "2026".to_string()),
            ("comment".to_string(), "A comment".to_string()),
            ("track".to_string(), "7".to_string()),
            ("genre".to_string(), "Rock".to_string()),
        ]
    );
}

#[test]
fn id3v1_is_ignored_when_ape_produced_metadata() {
    let (_, ctx, _) = demux_header(ID3V1_THEN_APE);
    let ours = dict_pairs(&ctx.metadata);
    assert_eq!(ours, ffprobe_tags("id3v1_then_ape", ID3V1_THEN_APE));
    // APE wins: no ID3v1-only keys.
    assert!(!ours.iter().any(|(k, _)| k == "genre" || k == "track" || k == "date"));
    assert_eq!(ours[0], ("title".to_string(), "Hello".to_string()));
}
