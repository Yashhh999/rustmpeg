//! Oracle differential for Matroska tags (`matroskadec.c`
//! `matroska_tags`/`matroska_convert_tag(s)` and `matroskaenc.c`
//! `mkv_write_simpletag`/`mkv_write_tag`/`mkv_write_tags`).
//!
//! Fixture: `tests/tags/tags.mkv`, produced by ffmpeg 9.1 from the crate's
//! `av_oracle.mkv` (rawvideo yuv420p 64x48 + pcm_s16le), the chapter file
//! `tests/tags/chapters.txt` and assorted metadata:
//!
//! ```text
//! ffmpeg -i av_oracle.mkv -i chapters.txt -map 0 -map_chapters 1 -c copy \
//!   -metadata title="Tagged Title" -metadata artist="The Artist" \
//!   -metadata comment="A comment" \
//!   -metadata creation_time="2024-01-02T03:04:05Z" \
//!   -metadata:s:v:0 comment="video comment" \
//!   -metadata:s:a:0 language=fra \
//!   -metadata:s:a:0 comment="audio comment" \
//!   -metadata:s:a:0 comment-en="english audio comment" tags.mkv
//! ```
//!
//! `tests/tags/ffprobe.json` is the matching
//! `ffprobe -show_format -show_streams -show_chapters -of json` output; the
//! expected dictionaries below are taken verbatim from it (key order
//! included - the demuxer's AVDictionary insertion order is observable).
//!
//! The mux direction is checked twice: our demuxer reads our Tags back and,
//! when `ffprobe` is on PATH, ffprobe reads the muxed file (the test is
//! skipped otherwise, the rest of the crate's tests never need the oracle
//! binaries).
//!
//! Limits: attachments are not demuxed/muxed, so attachment-targeted tags
//! are dropped; the muxer writes no DateUTC (av_parse_time is not ported), so
//! `creation_time` is not muxed; byte identity with matroskaenc.c is not
//! claimed (CRC-32, SegmentUID, UIDs and MuxingApp differ).

use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_matroska::mux::finish_buffer;
use rustmpeg_formats_matroska::{MatroskaDemuxer, MatroskaMuxer};
use rustmpeg_util::opt::AVDictionary;
use rustmpeg_util::{AVERROR_EOF, AVRational};

type Pairs = Vec<(String, String)>;

fn demux(data: &[u8]) -> AVFormatContext {
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("tags.mkv");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    // Drain packets so the fixture is also known to stay demuxable.
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    ctx
}

fn format_pairs(ctx: &AVFormatContext) -> Pairs {
    ctx.metadata
        .as_ref()
        .map(|d: &AVDictionary| {
            d.entries()
                .iter()
                .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
                .collect()
        })
        .unwrap_or_default()
}

fn pairs(md: &[(String, String)]) -> Pairs {
    md.to_vec()
}

#[test]
fn demux_oracle_tags_format_streams_chapters() {
    let data = std::fs::read("tests/tags/tags.mkv").expect("fixture");
    let ctx = demux(&data);
    assert_eq!(ctx.streams.len(), 2);

    // ffprobe.json -> format.tags
    assert_eq!(
        format_pairs(&ctx),
        vec![
            ("title".to_string(), "Tagged Title".to_string()),
            ("COMMENT".to_string(), "A comment".to_string()),
            (
                "creation_time".to_string(),
                "2024-01-02T03:04:05.000000Z".to_string()
            ),
            ("ARTIST".to_string(), "The Artist".to_string()),
            ("ENCODER".to_string(), "Lavf63.16.100".to_string()),
        ]
    );
    // ffprobe.json -> streams[0].tags
    assert_eq!(
        pairs(&ctx.streams[0].metadata),
        vec![
            ("ENCODER".to_string(), "Lavc63.24.100 rawvideo".to_string()),
            ("COMMENT".to_string(), "video comment".to_string()),
            ("DURATION".to_string(), "00:00:00.500000000".to_string()),
        ]
    );
    // ffprobe.json -> streams[1].tags
    assert_eq!(
        pairs(&ctx.streams[1].metadata),
        vec![
            ("language".to_string(), "fra".to_string()),
            ("ENCODER".to_string(), "Lavc63.24.100 pcm_s16le".to_string()),
            ("COMMENT".to_string(), "audio comment".to_string()),
            (
                "COMMENT-eng".to_string(),
                "english audio comment".to_string()
            ),
            ("DURATION".to_string(), "00:00:00.500000000".to_string()),
        ]
    );
    // ffprobe.json -> chapters[].tags
    let chapter_tags: Vec<Pairs> = ctx.chapters.iter().map(|c| pairs(&c.metadata)).collect();
    assert_eq!(
        chapter_tags,
        vec![
            vec![
                ("title".to_string(), "Intro".to_string()),
                ("COMMENT".to_string(), "chapter one comment".to_string()),
            ],
            vec![("title".to_string(), "Main Part".to_string())],
        ]
    );
}

fn dict(entries: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in entries {
        rustmpeg_util::av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

fn stream_with(metadata: &[(&str, &str)]) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("out.mkv");
    let st = ctx.new_stream();
    st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
    st.codecpar.width = 4;
    st.codecpar.height = 4;
    st.time_base = AVRational::new(1, 10);
    st.metadata = metadata
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    ctx
}

fn mux_bytes(ctx: &mut AVFormatContext) -> Vec<u8> {
    let mut io = MemoryIo::new_writable();
    let mut mux = MatroskaMuxer::new();
    mux.write_header(ctx, &mut io).expect("header");
    let mut pkt = rustmpeg_util::AVPacket::new(&vec![1u8; 24]);
    pkt.stream_index = 0;
    pkt.pts = 3;
    pkt.duration = 2;
    pkt.time_base = AVRational::new(1, 10);
    pkt.flags = rustmpeg_util::pkt_flag::KEY;
    mux.write_packet(ctx, &mut io, &pkt).expect("packet");
    mux.write_trailer(ctx, &mut io).expect("trailer");
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &mux, 100.0);
    bytes
}

#[test]
fn mux_tags_roundtrip_through_our_demuxer() {
    let mut ctx = stream_with(&[
        ("language", "fra"),
        ("title", "Track Title"),
        ("comment-en", "english"),
        ("comment", "plain"),
    ]);
    ctx.metadata = dict(&[
        ("title", "Mux Title"),    // Info Title, not a SimpleTag
        ("creation_time", "2024"), // skipped by mkv_check_tag_name
        ("encoding_tool", "tool"), // Info WritingApp, not a SimpleTag
        ("artist", "Band"),        // SimpleTag
        ("performer", "Lead"),     // converted to LEAD_PERFORMER
        ("comment", "A comment"),  // SimpleTag
    ]);
    ctx.chapters = vec![AVChapter {
        id: 5,
        time_base: AVRational::new(1, 1000),
        start: 0,
        end: 100,
        metadata: vec![
            ("title".to_string(), "Chap".to_string()),
            ("comment".to_string(), "chapter tag".to_string()),
        ],
    }];
    let bytes = mux_bytes(&mut ctx);
    let back = demux(&bytes);
    assert_eq!(back.streams.len(), 1);
    // Info: title + encoder (MuxingApp); Tags: ARTIST, performer (the mux
    // converts it to LEAD_PERFORMER, the demuxer converts it back), COMMENT.
    assert_eq!(
        format_pairs(&back),
        vec![
            ("title".to_string(), "Mux Title".to_string()),
            ("encoder".to_string(), "rustmpeg".to_string()),
            ("ARTIST".to_string(), "Band".to_string()),
            ("performer".to_string(), "Lead".to_string()),
            ("COMMENT".to_string(), "A comment".to_string()),
        ]
    );
    // TrackName/TrackLanguage from Tracks, then the track Tags. The DURATION
    // SimpleTag is patched by finish_buffer: pts 3 + duration 2 = 5 ticks of
    // 1/10 s = 0.5 s.
    assert_eq!(
        pairs(&back.streams[0].metadata),
        vec![
            ("language".to_string(), "fra".to_string()),
            ("title".to_string(), "Track Title".to_string()),
            ("COMMENT-eng".to_string(), "english".to_string()),
            ("COMMENT".to_string(), "plain".to_string()),
            ("DURATION".to_string(), "00:00:00.500000000".to_string()),
        ]
    );
    assert_eq!(back.chapters.len(), 1);
    assert_eq!(
        pairs(&back.chapters[0].metadata),
        vec![
            ("title".to_string(), "Chap".to_string()),
            ("COMMENT".to_string(), "chapter tag".to_string()),
        ]
    );
}

/// The first real FFmpeg `ffprobe` on PATH. Cargo prepends `target/debug`
/// to PATH, where this workspace's own (rustmpeg) ffprobe may live, so
/// candidates are filtered by their `-version` banner.
fn system_ffprobe() -> Option<std::path::PathBuf> {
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
            let text = String::from_utf8_lossy(&out.stdout);
            if out.status.success()
                && text.starts_with("ffprobe version")
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// `TAG:key=value` lines of one ffprobe invocation.
fn ffprobe_tag_lines(
    ffprobe: &std::path::Path,
    path: &std::path::Path,
    entries: &str,
) -> Vec<String> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            entries,
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("TAG:"))
        .map(str::to_string)
        .collect()
}

#[test]
fn mux_tags_read_back_by_ffprobe() {
    let mut ctx = stream_with(&[
        ("language", "fra"),
        ("title", "Track Title"),
        ("comment-en", "english"),
    ]);
    ctx.metadata = dict(&[("artist", "Band"), ("comment", "A comment")]);
    ctx.chapters = vec![AVChapter {
        id: 5,
        time_base: AVRational::new(1, 1000),
        start: 0,
        end: 100,
        metadata: vec![("comment".to_string(), "chapter tag".to_string())],
    }];
    let bytes = mux_bytes(&mut ctx);
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping the oracle read-back");
        return;
    };
    let path = std::env::temp_dir().join(format!("rustmpeg_mkv_tags_{}.mkv", std::process::id()));
    std::fs::write(&path, &bytes).expect("write temp mux");
    let format = ffprobe_tag_lines(&ffprobe, &path, "format_tags");
    let streams = ffprobe_tag_lines(&ffprobe, &path, "stream_tags");
    let chapters = ffprobe_tag_lines(&ffprobe, &path, "chapter_tags");
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        format,
        vec![
            "TAG:encoder=rustmpeg".to_string(),
            "TAG:ARTIST=Band".to_string(),
            "TAG:COMMENT=A comment".to_string(),
        ]
    );
    assert_eq!(
        streams,
        vec![
            "TAG:language=fra".to_string(),
            "TAG:title=Track Title".to_string(),
            "TAG:COMMENT-eng=english".to_string(),
            "TAG:DURATION=00:00:00.500000000".to_string(),
        ]
    );
    assert_eq!(chapters, vec!["TAG:COMMENT=chapter tag".to_string()]);
}
