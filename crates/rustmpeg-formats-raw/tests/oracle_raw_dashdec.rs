//! Oracle tests for the DASH demuxer (`libavformat/dashdec.c`, FFmpeg
//! release/9.1).
//!
//! The fixtures are a tiny VOD MPD (`SegmentTemplate media="seg$Number$.m4s"`,
//! `startNumber=0 duration=1 timescale=1`) plus three self-contained YUV4MPEG
//! fragments named `.m4s` (the extension is in the default
//! `allowed_extensions`; the *content* is probed as `yuv4mpegpipe`). The
//! fragments are embedded as hex, written to a temp dir, and demuxed both by
//! real ffprobe 9.1 and by [`DashDemuxer`]; the stream and packet fields are
//! compared.
//!
//! The embedded reference text below is real ffprobe 9.1 output captured with
//! the same fixtures (DISPOSITION noise removed).

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::InputFormat;
use rustmpeg_formats_raw::dashdec::DashDemuxer;
use rustmpeg_util::AVERROR_EOF;

// ---------------------------------------------------------------------------
// Embedded fixtures (hex)
// ---------------------------------------------------------------------------

/// The MPD manifest (467 bytes, CRLF line endings).
const MANIFEST_MPD: &str = "3c3f786d6c2076657273696f6e3d22312e302220656e636f64696e673d227574662d38223f3e0d0a3c4d504420786d6c6e733d2275726e3a6d7065673a444153483a736368656d613a4d50443a323031312220747970653d2273746174696322206d6564696150726573656e746174696f6e4475726174696f6e3d225054335322206d696e42756666657254696d653d2250543153222070726f66696c65733d2275726e3a6d7065673a646173683a70726f66696c653a69736f66662d6c6976653a32303131223e0d0a20203c506572696f643e0d0a202020203c41646170746174696f6e536574206d696d65547970653d22766964656f2f726177223e0d0a2020202020203c526570726573656e746174696f6e2069643d2231222062616e6477696474683d2231303030223e0d0a20202020202020203c5365676d656e7454656d706c617465206d656469613d22736567244e756d626572242e6d3473222073746172744e756d6265723d223022206475726174696f6e3d2231222074696d657363616c653d2231222f3e0d0a2020202020203c2f526570726573656e746174696f6e3e0d0a202020203c2f41646170746174696f6e5365743e0d0a20203c2f506572696f643e0d0a3c2f4d50443e0d0a";

/// Fragment 0 (59 bytes): `YUV4MPEG2 W2 H2 F25:1 Ip A1:1 C420\n` + 2 frames.
const SEG0_M4S: &str = "595556344d50454732205732204832204632353a312049702041313a3120433432300a4652414d450a0001020304054652414d450a060708090a0b";
/// Fragment 1 (59 bytes).
const SEG1_M4S: &str = "595556344d50454732205732204832204632353a312049702041313a3120433432300a4652414d450a0c0d0e0f10114652414d450a121314151617";
/// Fragment 2 (59 bytes).
const SEG2_M4S: &str = "595556344d50454732205732204832204632353a312049702041313a3120433432300a4652414d450a18191a1b1c1d4652414d450a1e1f20212223";

/// Embedded ffprobe 9.1 reference: `-show_streams` (selected fields).
/// `avg_frame_rate` is excluded: it is a framework-initialized field the DASH
/// demuxer never sets (ffprobe reports 0/0, the local `AVStream` default is
/// 0/1).
const EXPECTED_STREAMS: &str = "[STREAM]
codec_name=rawvideo
codec_type=video
width=2
height=2
time_base=1/25
TAG:variant_bitrate=1000
TAG:id=1
[/STREAM]
";

/// Embedded ffprobe 9.1 reference: `-show_packets` (selected fields). The
/// pts resets to 0 for each fragment (the nested demuxer is reopened per
/// fragment, exactly as upstream).
const EXPECTED_PACKETS: &str = "[PACKET]
stream_index=0
pts=0
dts=0
duration=1
size=6
pos=41
flags=K__
[/PACKET]
[PACKET]
stream_index=0
pts=1
dts=1
duration=1
size=6
pos=53
flags=K__
[/PACKET]
[PACKET]
stream_index=0
pts=0
dts=0
duration=1
size=6
pos=41
flags=K__
[/PACKET]
[PACKET]
stream_index=0
pts=1
dts=1
duration=1
size=6
pos=53
flags=K__
[/PACKET]
[PACKET]
stream_index=0
pts=0
dts=0
duration=1
size=6
pos=41
flags=K__
[/PACKET]
[PACKET]
stream_index=0
pts=1
dts=1
duration=1
size=6
pos=53
flags=K__
[/PACKET]
";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "hex fixture has odd length");
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16).expect("hex digit");
        let lo = (pair[1] as char).to_digit(16).expect("hex digit");
        out.push((hi * 16 + lo) as u8);
    }
    out
}

/// Walk PATH for `name`, skipping binaries whose `-version` mentions
/// "rustmpeg". Accepts any ffprobe/ffmpeg 9.x build.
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
        if (lower.contains("ffprobe version") || lower.contains("ffmpeg version"))
            && (lower.contains(" 9.") || lower.contains(" n9.") || lower.contains("9.1"))
        {
            return Some(cand);
        }
    }
    None
}

fn ffprobe_run(ffprobe: &Path, url: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error"]);
    cmd.args(args);
    cmd.arg(url);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Parse ffprobe's `[STREAM]`/`[PACKET]` marker output into sections of
/// key/value pairs (DISPOSITION noise dropped).
fn parse_sections(text: &str) -> Vec<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut cur: Option<Vec<(String, String)>> = None;
    for line in text.lines() {
        let line = line.trim();
        if line == "[STREAM]" || line == "[PACKET]" {
            cur = Some(Vec::new());
        } else if line == "[/STREAM]" || line == "[/PACKET]" {
            if let Some(c) = cur.take() {
                out.push(c);
            }
        } else if let Some(c) = cur.as_mut() {
            if line.starts_with("DISPOSITION:") || line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                c.push((k.to_string(), v.to_string()));
            }
        }
    }
    out
}

/// Write the embedded fixtures to `dir`. Returns the manifest path.
fn write_fixtures(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create fixture dir");
    std::fs::write(dir.join("manifest.mpd"), hex_decode(MANIFEST_MPD)).expect("write manifest");
    std::fs::write(dir.join("seg0.m4s"), hex_decode(SEG0_M4S)).expect("write seg0");
    std::fs::write(dir.join("seg1.m4s"), hex_decode(SEG1_M4S)).expect("write seg1");
    std::fs::write(dir.join("seg2.m4s"), hex_decode(SEG2_M4S)).expect("write seg2");
    dir.join("manifest.mpd")
}

// ---------------------------------------------------------------------------
// Our demuxer driver
// ---------------------------------------------------------------------------

struct OurOutput {
    streams: Vec<Vec<(String, String)>>,
    packets: Vec<Vec<(String, String)>>,
}

fn codec_name(id: i32) -> &'static str {
    match id {
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO => "rawvideo",
        _ => "unknown",
    }
}

fn run_our_demux(manifest_path: &Path) -> OurOutput {
    let manifest = std::fs::read(manifest_path).expect("read manifest");
    let mut demux = DashDemuxer::new();
    let mut ctx = AVFormatContext::new(manifest_path.to_str().expect("utf8 path"));
    let mut io = MemoryIo::from_slice(&manifest);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("read_header: {e}"));

    let mut streams = Vec::new();
    for st in &ctx.streams {
        let mut sec = Vec::new();
        sec.push(("codec_name".to_string(), codec_name(st.codecpar.codec_id).to_string()));
        sec.push((
            "codec_type".to_string(),
            match st.codecpar.codec_type {
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO => "video",
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO => "audio",
                _ => "unknown",
            }
            .to_string(),
        ));
        sec.push(("width".to_string(), st.codecpar.width.to_string()));
        sec.push(("height".to_string(), st.codecpar.height.to_string()));
        sec.push((
            "time_base".to_string(),
            format!("{}/{}", st.time_base.num, st.time_base.den),
        ));
        for (k, v) in &st.metadata {
            if k == "variant_bitrate" || k == "id" {
                sec.push((format!("TAG:{k}"), v.clone()));
            }
        }
        streams.push(sec);
    }

    let mut packets = Vec::new();
    let mut ncall = 0usize;
    loop {
        ncall += 1;
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                let mut sec = Vec::new();
                sec.push(("stream_index".to_string(), pkt.stream_index.to_string()));
                sec.push(("pts".to_string(), pkt.pts.to_string()));
                sec.push(("dts".to_string(), pkt.dts.to_string()));
                sec.push(("duration".to_string(), pkt.duration.to_string()));
                sec.push(("size".to_string(), pkt.size().to_string()));
                sec.push((
                    "pos".to_string(),
                    if pkt.pos == -1 { "N/A".to_string() } else { pkt.pos.to_string() },
                ));
                sec.push((
                    "flags".to_string(),
                    if pkt.is_key() { "K__".to_string() } else { "___".to_string() },
                ));
                packets.push(sec);
            }
            // FFERROR_REDO: a component hit EOF; av_read_frame retries.
            Err(e) if e == rustmpeg_util::fferrtag(b'R', b'E', b'D', b'O') => continue,
            // AVERROR_EOF: clean end. AVERROR_INVALIDDATA: reading past the
            // last fragment makes the reopen probe fail, which upstream
            // dash_read_packet returns as-is (ffprobe treats it as EOF).
            Err(e) if e == AVERROR_EOF || e == rustmpeg_util::AVERROR_INVALIDDATA => break,
            Err(e) => panic!("read_packet call#{ncall}: {e} (packets so far={})", packets.len()),
        }
    }
    OurOutput { streams, packets }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_dash_segmenttemplate_y4m() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found");
        return;
    };
    let dir = std::env::temp_dir().join("rustmpeg_dash_oracle");
    let manifest = write_fixtures(&dir);
    let url = manifest.to_str().expect("utf8 path");

    let streams_txt = ffprobe_run(
        &ffprobe,
        url,
        &[
            "-show_streams",
            "-show_entries",
            "stream=codec_name,codec_type,width,height,time_base",
        ],
    )
    .expect("ffprobe streams");
    let packets_txt = ffprobe_run(
        &ffprobe,
        url,
        &[
            "-show_packets",
            "-show_entries",
            "packet=stream_index,pts,dts,duration,size,pos,flags",
        ],
    )
    .expect("ffprobe packets");

    let ffprobe_streams = parse_sections(&streams_txt);
    let ffprobe_packets = parse_sections(&packets_txt);

    // Embedded reference sanity (the fixtures are deterministic).
    assert_eq!(parse_sections(EXPECTED_STREAMS), ffprobe_streams);
    assert_eq!(parse_sections(EXPECTED_PACKETS), ffprobe_packets);

    // Our demuxer vs the live ffprobe reference.
    let our = run_our_demux(&manifest);
    assert_eq!(our.streams, ffprobe_streams);
    assert_eq!(our.packets, ffprobe_packets);
}

#[test]
fn dash_demux_embedded_reference_without_ffprobe() {
    // Self-contained check: our demuxer against the embedded ffprobe
    // reference (no live ffprobe needed).
    let dir = std::env::temp_dir().join("rustmpeg_dash_oracle_self");
    let manifest = write_fixtures(&dir);
    let our = run_our_demux(&manifest);
    assert_eq!(our.streams, parse_sections(EXPECTED_STREAMS));
    assert_eq!(our.packets, parse_sections(EXPECTED_PACKETS));
}

#[test]
fn dash_probe_scores() {
    use rustmpeg_formats_raw::dashdec::DashDemuxer;
    let d = DashDemuxer::new();
    // <MPD without a profile string scores 0.
    assert_eq!(d.probe(b"<MPD></MPD>"), 0);
    // A known profile scores AVPROBE_SCORE_MAX.
    assert_eq!(
        d.probe(b"<MPD profiles=\"urn:mpeg:dash:profile:isoff-live:2011\"></MPD>"),
        100
    );
    // Any dash:profile scores AVPROBE_SCORE_MAX.
    assert_eq!(
        d.probe(b"<MPD profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\"></MPD>"),
        100
    );
    assert_eq!(d.probe(b"<MPD profiles=\"dash:profile:x\"></MPD>"), 100);
    // Case-insensitive.
    assert_eq!(d.probe(b"<mpd profiles=\"DASH:PROFILE:x\"></mpd>"), 100);
    // Not an MPD.
    assert_eq!(d.probe(b"not a manifest"), 0);
}

#[test]
fn dash_demux_name_and_long_name() {
    let d = DashDemuxer::new();
    assert_eq!(d.name(), "dash");
    assert_eq!(d.long_name(), "Dynamic Adaptive Streaming over HTTP");
}
