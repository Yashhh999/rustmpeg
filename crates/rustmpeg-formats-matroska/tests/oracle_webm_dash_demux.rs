//! Oracle differential for the `webm_dash_manifest` demuxer half of
//! `libavformat/matroskadec.c` (FFmpeg release/9.1).
//!
//! Fixture: `tests/fixtures/av12.webm` (VP8 64x48 + Vorbis 44100 mono, 12 s).
//! The expected stream metadata are the `stream_tags` recorded in
//! `tests/fixtures/dash_manifest_meta.txt`, captured from:
//!
//! ```text
//! ffprobe -f webm_dash_manifest -show_entries stream_tags av12.webm
//! ```
//!
//! The live and explicit-bandwidth variants are compared live against
//! system `ffprobe -f webm_dash_manifest` when it is on PATH:
//!
//! ```text
//! ffprobe -v error -f webm_dash_manifest -live 1 \
//!         -select_streams 0 -show_entries stream_tags -of default=nw=1 av12.webm
//! ffprobe -v error -f webm_dash_manifest -bandwidth 123456 \
//!         -select_streams 0 -show_entries stream_tags -of default=nw=1 av12.webm
//! ```

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_matroska::webmdashdemux::{
    BANDWIDTH, CLUSTER_KEYFRAME, CUES_END, CUES_START, CUE_TIMESTAMPS, DURATION, FILENAME,
    INITIALIZATION_RANGE, TRACK_NUMBER,
};
use rustmpeg_formats_matroska::WebmDashManifestDemuxer;
use rustmpeg_util::AVERROR_EOF;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/av12.webm")
}

fn metadata_lines(ctx: &AVFormatContext) -> Vec<Vec<String>> {
    ctx.streams
        .iter()
        .map(|st| {
            st.metadata
                .iter()
                .map(|(k, v)| format!("TAG:{k}={v}"))
                .collect()
        })
        .collect()
}

fn run_demux(
    is_live: bool,
    bandwidth: i32,
) -> (WebmDashManifestDemuxer, AVFormatContext, MemoryIo) {
    let data = std::fs::read(fixture_path()).expect("av12.webm");
    let mut demux = WebmDashManifestDemuxer::new();
    demux.set_live(is_live);
    demux.set_bandwidth(bandwidth);
    let mut ctx = AVFormatContext::new("av12.webm");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    (demux, ctx, io)
}

fn expected_full() -> Vec<Vec<String>> {
    vec![
        vec![
            "TAG:ENCODER=Lavc63.24.100 libvpx".to_string(),
            "TAG:DURATION=00:00:12.000000000".to_string(),
            format!("TAG:{DURATION}=12003"),
            format!("TAG:{INITIALIZATION_RANGE}=3982"),
            format!("TAG:{FILENAME}=av12.webm"),
            format!("TAG:{TRACK_NUMBER}=1"),
            format!("TAG:{CUES_START}=62830"),
            format!("TAG:{CUES_END}=63050"),
            format!("TAG:{BANDWIDTH}=35918"),
            format!("TAG:{CLUSTER_KEYFRAME}=1"),
            format!("TAG:{CUE_TIMESTAMPS}=0,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,11000"),
        ],
        vec![
            "TAG:ENCODER=Lavc63.24.100 libvorbis".to_string(),
            "TAG:DURATION=00:00:12.003000000".to_string(),
        ],
    ]
}

#[test]
fn demux_manifest_metadata_matches_fixture() {
    let (demux, ctx, _io) = run_demux(false, 0);
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(metadata_lines(&ctx), expected_full());
    // Constants match the upstream metadata keys.
    assert_eq!(INITIALIZATION_RANGE, "webm_dash_manifest_initialization_range");
    assert_eq!(CUES_START, "webm_dash_manifest_cues_start");
    assert_eq!(CUES_END, "webm_dash_manifest_cues_end");
    assert_eq!(FILENAME, "webm_dash_manifest_file_name");
    assert_eq!(BANDWIDTH, "webm_dash_manifest_bandwidth");
    assert_eq!(DURATION, "webm_dash_manifest_duration");
    assert_eq!(CLUSTER_KEYFRAME, "webm_dash_manifest_cluster_keyframe");
    assert_eq!(CUE_TIMESTAMPS, "webm_dash_manifest_cue_timestamps");
    assert_eq!(TRACK_NUMBER, "webm_dash_manifest_track_number");
    // Internal demux state: Cues parsed and the first cluster located.
    assert_eq!(demux.matroska.cues.len(), 12);
    assert_eq!(demux.matroska.first_cluster_pos, Some(3983));
    assert_eq!(demux.matroska.segment_start, 48);
    let _ = demux;
}

#[test]
fn read_packet_is_always_eof() {
    let (mut demux, mut ctx, mut io) = run_demux(false, 0);
    match demux.read_packet(&mut ctx, &mut io) {
        Err(e) => assert_eq!(e, AVERROR_EOF),
        Ok(_) => panic!("webm_dash_manifest read_packet must return AVERROR_EOF"),
    }
}

#[test]
fn live_mode_skips_cues_metadata() {
    let (_demux, ctx, _io) = run_demux(true, 0);
    assert_eq!(
        metadata_lines(&ctx),
        vec![
            vec![
                "TAG:ENCODER=Lavc63.24.100 libvpx".to_string(),
                "TAG:DURATION=00:00:12.000000000".to_string(),
                format!("TAG:{FILENAME}=av12.webm"),
                format!("TAG:{TRACK_NUMBER}=1"),
            ],
            vec![
                "TAG:ENCODER=Lavc63.24.100 libvorbis".to_string(),
                "TAG:DURATION=00:00:12.003000000".to_string(),
            ],
        ]
    );
}

#[test]
fn explicit_bandwidth_option_replaces_computed_value() {
    let (_demux, ctx, _io) = run_demux(false, 123456);
    assert_eq!(
        metadata_lines(&ctx)[0],
        vec![
            "TAG:ENCODER=Lavc63.24.100 libvpx".to_string(),
            "TAG:DURATION=00:00:12.000000000".to_string(),
            format!("TAG:{DURATION}=12003"),
            format!("TAG:{INITIALIZATION_RANGE}=3982"),
            format!("TAG:{FILENAME}=av12.webm"),
            format!("TAG:{TRACK_NUMBER}=1"),
            format!("TAG:{CUES_START}=62830"),
            format!("TAG:{CUES_END}=63050"),
            format!("TAG:{CUE_TIMESTAMPS}=0,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,11000"),
            format!("TAG:{CLUSTER_KEYFRAME}=1"),
            format!("TAG:{BANDWIDTH}=123456"),
        ]
    );
}

// ------------------------------------------------------------- ffprobe side

fn system_ffprobe() -> Option<PathBuf> {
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
            if out.status.success() && text.starts_with("ffprobe version") && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

fn ffprobe_tag_lines(ffprobe: &Path, extra_args: &[&str]) -> Vec<String> {
    let fixture = fixture_path();
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error", "-f", "webm_dash_manifest"]);
    cmd.args(extra_args);
    cmd.args([
        "-select_streams",
        "0",
        "-show_entries",
        "stream_tags",
        "-of",
        "default=nw=1",
    ]);
    cmd.arg(&fixture);
    let out = cmd.output().expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

#[test]
fn metadata_matches_live_ffprobe() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping webm_dash_manifest oracle");
        return;
    };
    // default
    let (_demux, ctx, _io) = run_demux(false, 0);
    assert_eq!(metadata_lines(&ctx)[0], ffprobe_tag_lines(&ffprobe, &[]));
    // live
    let (_demux, ctx, _io) = run_demux(true, 0);
    assert_eq!(
        metadata_lines(&ctx)[0],
        ffprobe_tag_lines(&ffprobe, &["-live", "1"])
    );
    // explicit bandwidth
    let (_demux, ctx, _io) = run_demux(false, 123456);
    assert_eq!(
        metadata_lines(&ctx)[0],
        ffprobe_tag_lines(&ffprobe, &["-bandwidth", "123456"])
    );
}
