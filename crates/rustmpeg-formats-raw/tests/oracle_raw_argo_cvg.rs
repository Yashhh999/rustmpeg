//! Differential oracle tests for the Argonaut Games CVG demuxer and muxer
//! (`libavformat/argo_cvg.c`, `ff_argo_cvg_demuxer` / `ff_argo_cvg_muxer`,
//! FFmpeg release/9.1).
//!
//! The fixture bytes are embedded as hex below (the same bytes as
//! `tests/argo_cvg/*.hex`, crafted by `tests/argo_cvg/gen_fixtures.py`).
//! The expected stream/packet values were recorded from real ffprobe 9.1
//! (Gyan full build) output (`-f argo_cvg -show_format -show_streams
//! -show_packets`). When a real ffprobe/ffmpeg is found on `PATH` (binaries
//! whose `-version` mentions "rustmpeg" are skipped) the test re-runs the
//! oracle on the embedded fixtures and compares live, so the recorded
//! expectations are re-validated against FFmpeg 9.1 on every run; without
//! one it falls back to the recorded expectations only.
//!
//! What the port owns vs. what demux.c adds:
//! * argo_cvg: stream parameters/time base/start/duration/nb_frames and the
//!   packet pts/duration/size/pos (the CORRUPT flag from a short
//!   `av_get_packet` read is cleared). dts and the KEY flag are demux.c's,
//!   so the raw demuxer leaves them unset.
//! * The muxer writes header + payload + patched size/checksum. Both mux
//!   references are round-trip fixed points: `ffmpeg -c copy` reproduces
//!   the input byte for byte.
//!
//! The probe is filename based (`av_match_ext(filename, "cvg")`); the local
//! `InputFormat::probe` has no filename and returns 0 like upstream does for
//! a non-`.cvg` name. `probe_with_filename` implements the whole C probe.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_PSX};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::argo_cvg::{
    ArgoCvgDemuxer, ArgoCvgMuxer, probe_with_filename,
};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational, pkt_flag,
};

/// Decode a hex string (whitespace separated or packed) into bytes.
fn from_hex(s: &str) -> Vec<u8> {
    let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(cleaned.len() % 2, 0, "odd hex length");
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for i in 0..cleaned.len() / 2 {
        out.push(u8::from_str_radix(&cleaned[2 * i..2 * i + 2], 16).unwrap());
    }
    out
}

fn tmpdir() -> PathBuf {
    let base = std::env::var_os("TEMP")
        .or_else(|| std::env::var_os("TMP"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let d = base.join(format!("rustmpeg_argo_cvg_{}_{}", std::process::id(), nanos));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn write_tmp(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, data).unwrap();
    p
}

/// Walk `PATH` for `name` (ffprobe/ffmpeg), skipping rustmpeg shadow builds
/// whose `-version` output mentions "rustmpeg".
fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for cand in [dir.join(format!("{name}.exe")), dir.join(name)] {
            if !cand.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            let mut txt = String::new();
            txt.push_str(&String::from_utf8_lossy(&out.stdout));
            txt.push_str(&String::from_utf8_lossy(&out.stderr));
            if txt.to_ascii_lowercase().contains("rustmpeg") {
                continue;
            }
            if txt.contains("ffprobe version") || txt.contains("ffmpeg version") {
                return Some(cand);
            }
        }
    }
    None
}

/// `ffprobe -v error -f argo_cvg -show_format -show_streams -show_packets`
/// stdout + exit code (the recorded references' stdout is identical; the
/// banner/log goes to stderr).
fn run_ffprobe(ffprobe: &Path, file: &Path) -> (String, i32) {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-f",
            "argo_cvg",
            "-show_format",
            "-show_streams",
            "-show_packets",
        ])
        .arg(file)
        .output()
        .unwrap_or_else(|e| panic!("ffprobe {}: {e}", file.display()));
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        out.status.code().unwrap_or(-1),
    )
}

/// `ffmpeg -v error -f argo_cvg -i in -c copy [opts] -f argo_cvg -y out`.
fn run_ffmpeg_mux(ffmpeg: &Path, input: &Path, output: &Path, opts: &[&str]) -> i32 {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-f", "argo_cvg", "-i"]);
    cmd.arg(input);
    cmd.args(["-c", "copy"]);
    cmd.args(opts);
    cmd.args(["-f", "argo_cvg", "-y"]);
    cmd.arg(output);
    cmd.output()
        .unwrap_or_else(|e| panic!("ffmpeg {}: {e}", ffmpeg.display()))
        .status
        .code()
        .unwrap_or(-1)
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone, PartialEq)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
}

#[derive(Debug, Default, Clone)]
struct Expected {
    packets: Vec<RefPacket>,
    stream: Vec<(String, String)>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

/// Parse ffprobe `-show_format -show_streams -show_packets` stdout.
fn parse_ffprobe(text: &str, rc: i32) -> Expected {
    let mut exp = Expected { rc, ..Expected::default() };
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                exp.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                exp.stream = std::mem::take(&mut stream);
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => exp.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    exp
}

fn kv(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn stream_field<'a>(exp: &'a Expected, _idx: usize, key: &str) -> Option<&'a str> {
    // Single-stream format: the expectations are a flat key/value list.
    exp.stream
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn stream_i64(exp: &Expected, idx: usize, key: &str) -> Option<i64> {
    stream_field(exp, idx, key).and_then(parse_num)
}

fn format_field<'a>(exp: &'a Expected, key: &str) -> Option<&'a str> {
    exp.format
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn stream_time_base(exp: &Expected, idx: usize) -> AVRational {
    let tb = stream_field(exp, idx, "time_base").unwrap();
    let (n, d) = tb.split_once('/').unwrap();
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

fn codec_tag(exp: &Expected, idx: usize) -> u32 {
    let tag = stream_field(exp, idx, "codec_tag").unwrap();
    u32::from_str_radix(tag.trim_start_matches("0x"), 16).unwrap()
}

/// One embedded fixture: hex bytes, the URL basename the demuxer sees, the
/// probe score, the header error (if any), and the recorded ffprobe 9.1
/// expectations.
struct Fixture {
    name: &'static str,
    hex: &'static str,
    url: &'static str,
    probe: i32,
    header_error: Option<i32>,
    packets: Vec<RefPacket>,
    stream: Vec<(String, String)>,
    format: Vec<(String, String)>,
    rc: i32,
}

// ---------------------------------------------------------------------------
// Embedded fixtures (hex) and the recorded ffprobe 9.1 expectations.
// Generated from tests/argo_cvg/ by the scratch gen_data.py; the bytes
// are identical to tests/argo_cvg/*.hex and the expectations to
// tests/argo_cvg/*.ffprobe.txt (real ffprobe 9.1, -f argo_cvg).
// ---------------------------------------------------------------------------

const CVG_BASIC_HEX: &str = concat!(
    "18060000000000000100000030557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f",
    "6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f",
    "54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f",
    "44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f",
    "34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff",
    "24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef",
    "14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf",
    "04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacf",
    "f4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abf",
    "e4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aaf",
    "d4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9f",
    "c4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8f",
    "b4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7f",
    "a4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f",
    "94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f",
    "84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f",
    "7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f",
    "6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f",
    "54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f",
    "44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f",
    "34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff",
    "24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef",
    "14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf",
    "04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacf",
    "f4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abf",
    "e4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aaf",
    "d4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9f",
    "c4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8f",
    "b4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7f",
    "a4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f",
    "94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f",
    "84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f",
    "7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b77040300",
);

const CVG_LOOP_HEX: &str = concat!(
    "280000000100000000000000557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd079100000",
);

const CVG_SHORT_PAYLOAD_HEX: &str = concat!(
    "1c0000000000000001000000c4e90e33587da2c7ec11365b80a5caef14395e83e3090000",
);

const CVG_BLOCKS_EOF_HEX: &str = concat!(
    "280000000000000001000000e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f8",
    "1d42678c4d140000",
);

const CVG_OVERRIDE_HEX: &str = concat!(
    "285c0000000000000100000033587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92",
    "b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82",
    "a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d72",
    "97bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d62",
    "87acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52",
    "779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42",
    "678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32",
    "577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22",
    "476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12",
    "375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02",
    "274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2",
    "173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2",
    "072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2",
    "f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2",
    "e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2",
    "d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2",
    "c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489ae0b142600",
);

const CVG_BAD_SIZE_HEX: &str = concat!(
    "0700000000000000010000007a9fc4e90e33587da2c7ec11365b80a500080000",
);

const CVG_TRUNCATED_HEX: &str = concat!(
    "4800000000000000010000009fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51ad9100000",
);

const CVG_BASIC_MUX_HEX: &str = concat!(
    "18060000000000000100000030557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f",
    "6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f",
    "54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f",
    "44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f",
    "34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff",
    "24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef",
    "14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf",
    "04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacf",
    "f4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abf",
    "e4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aaf",
    "d4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9f",
    "c4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8f",
    "b4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7f",
    "a4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f",
    "94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f",
    "84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f",
    "7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f",
    "6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f",
    "54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f",
    "44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f",
    "34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff",
    "24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef",
    "14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf",
    "04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacf",
    "f4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abf",
    "e4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aaf",
    "d4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9f",
    "c4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8f",
    "b4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7f",
    "a4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f",
    "94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f",
    "84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f",
    "7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b77040300",
);

const CVG_LOOP_MUX_HEX: &str = concat!(
    "280000000100000000000000557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd079100000",
);

/// The embedded fixtures and their recorded ffprobe 9.1 expectations.
fn fixtures() -> Vec<Fixture> {
    vec![
        Fixture {
            name: "cvg_basic",
            hex: CVG_BASIC_HEX,
            url: "cvg_basic.cvg",
            probe: 26,
            header_error: None,
            packets: vec![
                RefPacket { stream_index: 0, pts: Some(0), dts: Some(0), duration: Some(896), size: 512, pos: Some(12), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(896), dts: Some(896), duration: Some(896), size: 512, pos: Some(524), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(1792), dts: Some(1792), duration: Some(896), size: 512, pos: Some(1036), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(2688), dts: Some(2688), duration: Some(28), size: 16, pos: Some(1548), flags: "K__".to_string() },
            ],
            stream: kv(&[("codec_name", "adpcm_psx"), ("codec_type", "audio"), ("codec_tag", "0x0000"), ("sample_rate", "22050"), ("channels", "1"), ("channel_layout", "mono"), ("time_base", "1/22050"), ("start_pts", "0"), ("duration_ts", "2716"), ("nb_frames", "97"), ("bit_rate", "88200"), ("TAG:loop", "0"), ("TAG:reverb", "1"), ("TAG:checksum", "197751")]),
            format: kv(&[("format_name", "argo_cvg"), ("format_long_name", "Argonaut Games CVG"), ("nb_streams", "1"), ("probe_score", "0")]),
            rc: 0,
        },
        Fixture {
            name: "cvg_loop",
            hex: CVG_LOOP_HEX,
            url: "cvg_loop.cvg",
            probe: 26,
            header_error: None,
            packets: vec![
                RefPacket { stream_index: 0, pts: Some(0), dts: Some(0), duration: Some(56), size: 32, pos: Some(12), flags: "K__".to_string() },
            ],
            stream: kv(&[("codec_name", "adpcm_psx"), ("codec_type", "audio"), ("codec_tag", "0x0000"), ("sample_rate", "22050"), ("channels", "1"), ("channel_layout", "mono"), ("time_base", "1/22050"), ("start_pts", "0"), ("duration_ts", "56"), ("nb_frames", "2"), ("bit_rate", "88200"), ("TAG:loop", "1"), ("TAG:reverb", "0"), ("TAG:checksum", "4217")]),
            format: kv(&[("format_name", "argo_cvg"), ("format_long_name", "Argonaut Games CVG"), ("nb_streams", "1"), ("probe_score", "0")]),
            rc: 0,
        },
        Fixture {
            name: "cvg_short_payload",
            hex: CVG_SHORT_PAYLOAD_HEX,
            url: "cvg_short_payload.cvg",
            probe: 26,
            header_error: None,
            packets: vec![
                RefPacket { stream_index: 0, pts: Some(0), dts: Some(0), duration: Some(28), size: 16, pos: Some(12), flags: "K__".to_string() },
            ],
            stream: kv(&[("codec_name", "adpcm_psx"), ("codec_type", "audio"), ("codec_tag", "0x0000"), ("sample_rate", "22050"), ("channels", "1"), ("channel_layout", "mono"), ("time_base", "1/22050"), ("start_pts", "0"), ("duration_ts", "28"), ("nb_frames", "1"), ("bit_rate", "88200"), ("TAG:loop", "0"), ("TAG:reverb", "1"), ("TAG:checksum", "2531")]),
            format: kv(&[("format_name", "argo_cvg"), ("format_long_name", "Argonaut Games CVG"), ("nb_streams", "1"), ("probe_score", "0")]),
            rc: 0,
        },
        Fixture {
            name: "cvg_blocks_eof",
            hex: CVG_BLOCKS_EOF_HEX,
            url: "cvg_blocks_eof.cvg",
            probe: 26,
            header_error: None,
            packets: vec![
                RefPacket { stream_index: 0, pts: Some(0), dts: Some(0), duration: Some(56), size: 32, pos: Some(12), flags: "K__".to_string() },
            ],
            stream: kv(&[("codec_name", "adpcm_psx"), ("codec_type", "audio"), ("codec_tag", "0x0000"), ("sample_rate", "22050"), ("channels", "1"), ("channel_layout", "mono"), ("time_base", "1/22050"), ("start_pts", "0"), ("duration_ts", "56"), ("nb_frames", "2"), ("bit_rate", "88200"), ("TAG:loop", "0"), ("TAG:reverb", "1"), ("TAG:checksum", "4174622345")]),
            format: kv(&[("format_name", "argo_cvg"), ("format_long_name", "Argonaut Games CVG"), ("nb_streams", "1"), ("probe_score", "0")]),
            rc: 0,
        },
        Fixture {
            name: "cvg_override",
            hex: CVG_OVERRIDE_HEX,
            url: "CRYS.CVG",
            probe: 26,
            header_error: None,
            packets: vec![
                RefPacket { stream_index: 0, pts: Some(0), dts: Some(0), duration: Some(896), size: 512, pos: Some(12), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(896), dts: Some(896), duration: Some(896), size: 512, pos: Some(524), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(1792), dts: Some(1792), duration: Some(896), size: 512, pos: Some(1036), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(2688), dts: Some(2688), duration: Some(896), size: 512, pos: Some(1548), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(3584), dts: Some(3584), duration: Some(896), size: 512, pos: Some(2060), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(4480), dts: Some(4480), duration: Some(896), size: 512, pos: Some(2572), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(5376), dts: Some(5376), duration: Some(896), size: 512, pos: Some(3084), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(6272), dts: Some(6272), duration: Some(896), size: 512, pos: Some(3596), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(7168), dts: Some(7168), duration: Some(896), size: 512, pos: Some(4108), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(8064), dts: Some(8064), duration: Some(896), size: 512, pos: Some(4620), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(8960), dts: Some(8960), duration: Some(896), size: 512, pos: Some(5132), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(9856), dts: Some(9856), duration: Some(896), size: 512, pos: Some(5644), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(10752), dts: Some(10752), duration: Some(896), size: 512, pos: Some(6156), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(11648), dts: Some(11648), duration: Some(896), size: 512, pos: Some(6668), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(12544), dts: Some(12544), duration: Some(896), size: 512, pos: Some(7180), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(13440), dts: Some(13440), duration: Some(896), size: 512, pos: Some(7692), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(14336), dts: Some(14336), duration: Some(896), size: 512, pos: Some(8204), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(15232), dts: Some(15232), duration: Some(896), size: 512, pos: Some(8716), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(16128), dts: Some(16128), duration: Some(896), size: 512, pos: Some(9228), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(17024), dts: Some(17024), duration: Some(896), size: 512, pos: Some(9740), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(17920), dts: Some(17920), duration: Some(896), size: 512, pos: Some(10252), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(18816), dts: Some(18816), duration: Some(896), size: 512, pos: Some(10764), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(19712), dts: Some(19712), duration: Some(896), size: 512, pos: Some(11276), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(20608), dts: Some(20608), duration: Some(896), size: 512, pos: Some(11788), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(21504), dts: Some(21504), duration: Some(896), size: 512, pos: Some(12300), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(22400), dts: Some(22400), duration: Some(896), size: 512, pos: Some(12812), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(23296), dts: Some(23296), duration: Some(896), size: 512, pos: Some(13324), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(24192), dts: Some(24192), duration: Some(896), size: 512, pos: Some(13836), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(25088), dts: Some(25088), duration: Some(896), size: 512, pos: Some(14348), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(25984), dts: Some(25984), duration: Some(896), size: 512, pos: Some(14860), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(26880), dts: Some(26880), duration: Some(896), size: 512, pos: Some(15372), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(27776), dts: Some(27776), duration: Some(896), size: 512, pos: Some(15884), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(28672), dts: Some(28672), duration: Some(896), size: 512, pos: Some(16396), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(29568), dts: Some(29568), duration: Some(896), size: 512, pos: Some(16908), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(30464), dts: Some(30464), duration: Some(896), size: 512, pos: Some(17420), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(31360), dts: Some(31360), duration: Some(896), size: 512, pos: Some(17932), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(32256), dts: Some(32256), duration: Some(896), size: 512, pos: Some(18444), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(33152), dts: Some(33152), duration: Some(896), size: 512, pos: Some(18956), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(34048), dts: Some(34048), duration: Some(896), size: 512, pos: Some(19468), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(34944), dts: Some(34944), duration: Some(896), size: 512, pos: Some(19980), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(35840), dts: Some(35840), duration: Some(896), size: 512, pos: Some(20492), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(36736), dts: Some(36736), duration: Some(896), size: 512, pos: Some(21004), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(37632), dts: Some(37632), duration: Some(896), size: 512, pos: Some(21516), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(38528), dts: Some(38528), duration: Some(896), size: 512, pos: Some(22028), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(39424), dts: Some(39424), duration: Some(896), size: 512, pos: Some(22540), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(40320), dts: Some(40320), duration: Some(896), size: 512, pos: Some(23052), flags: "K__".to_string() },
                RefPacket { stream_index: 0, pts: Some(41216), dts: Some(41216), duration: Some(56), size: 32, pos: Some(23564), flags: "K__".to_string() },
            ],
            stream: kv(&[("codec_name", "adpcm_psx"), ("codec_type", "audio"), ("codec_tag", "0x0000"), ("sample_rate", "88200"), ("channels", "1"), ("channel_layout", "mono"), ("time_base", "1/88200"), ("start_pts", "0"), ("duration_ts", "41272"), ("nb_frames", "1474"), ("bit_rate", "352800"), ("TAG:loop", "0"), ("TAG:reverb", "1"), ("TAG:checksum", "2495499")]),
            format: kv(&[("format_name", "argo_cvg"), ("format_long_name", "Argonaut Games CVG"), ("nb_streams", "1"), ("probe_score", "0")]),
            rc: 0,
        },
        Fixture {
            name: "cvg_bad_size",
            hex: CVG_BAD_SIZE_HEX,
            url: "cvg_bad_size.cvg",
            probe: 0,
            header_error: Some(AVERROR_INVALIDDATA),
            packets: vec![],
            stream: kv(&[]),
            format: kv(&[]),
            rc: 1,
        },
        Fixture {
            name: "cvg_truncated",
            hex: CVG_TRUNCATED_HEX,
            url: "cvg_truncated.cvg",
            probe: 26,
            header_error: Some(AVERROR_EOF),
            packets: vec![],
            stream: kv(&[]),
            format: kv(&[]),
            rc: 1,
        },
    ]
}


/// Build the owned expectations for a fixture.
fn expected(f: &Fixture) -> Expected {
    Expected {
        packets: f.packets.clone(),
        stream: f.stream.clone(),
        format: f.format.clone(),
        rc: f.rc,
    }
}

/// Compare two ffprobe-derived expectations (live vs recorded). Only the
/// fields the recorded table carries are compared; `filename` and the
/// volatile `*_time` / disposition fields are ignored.
fn assert_expected_eq(label: &str, live: &Expected, exp: &Expected) {
    assert_eq!(live.rc, exp.rc, "{label}: rc");
    assert_eq!(live.packets.len(), exp.packets.len(), "{label}: packet count");
    for (i, (a, b)) in live.packets.iter().zip(&exp.packets).enumerate() {
        assert_eq!(a.stream_index, b.stream_index, "{label}: pkt {i} stream_index");
        assert_eq!(a.pts, b.pts, "{label}: pkt {i} pts");
        assert_eq!(a.dts, b.dts, "{label}: pkt {i} dts");
        assert_eq!(a.duration, b.duration, "{label}: pkt {i} duration");
        assert_eq!(a.size, b.size, "{label}: pkt {i} size");
        assert_eq!(a.pos, b.pos, "{label}: pkt {i} pos");
        assert_eq!(a.flags, b.flags, "{label}: pkt {i} flags");
    }
    for (k, v) in &exp.stream {
        assert_eq!(
            stream_field(live, 0, k),
            Some(v.as_str()),
            "{label}: stream {k}"
        );
    }
    for (k, v) in &exp.format {
        assert_eq!(
            format_field(live, k),
            Some(v.as_str()),
            "{label}: format {k}"
        );
    }
}

/// Run the Rust demuxer over `data` and compare against the expectations.
fn assert_demux(f: &Fixture, data: &[u8], exp: &Expected) {
    // The full C probe (filename based); the trait probe has no filename.
    assert_eq!(
        probe_with_filename(data, f.url),
        f.probe,
        "{}: probe_with_filename",
        f.name
    );
    let mut demux = ArgoCvgDemuxer::new();
    assert_eq!(demux.probe(data), 0, "{}: trait probe (no filename)", f.name);
    assert_eq!(demux.name(), "argo_cvg", "{}: name", f.name);
    assert_eq!(
        demux.long_name(),
        "Argonaut Games CVG",
        "{}: long name",
        f.name
    );

    let mut ctx = AVFormatContext::new(f.url);
    let mut io = MemoryIo::from_slice(data);
    match demux.read_header(&mut ctx, &mut io) {
        Err(e) => {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(exp.rc, 1, "{}: ffprobe rc", f.name);
            assert!(exp.stream.is_empty(), "{}: no streams on error", f.name);
            assert!(exp.packets.is_empty(), "{}: no packets on error", f.name);
            return;
        }
        Ok(()) => {
            assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        }
    }

    assert_eq!(ctx.format_name, "argo_cvg", "{}: format name", f.name);
    assert_eq!(
        ctx.format_long_name,
        "Argonaut Games CVG",
        "{}: long name",
        f.name
    );
    assert_eq!(
        format_field(exp, "format_name"),
        Some("argo_cvg"),
        "{}: oracle format name",
        f.name
    );
    assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_type,
        AVMEDIA_TYPE_AUDIO,
        "{}: codec type",
        f.name
    );
    assert_eq!(
        st.codecpar.codec_id,
        AV_CODEC_ID_ADPCM_PSX,
        "{}: codec id",
        f.name
    );
    assert_eq!(st.codecpar.codec_tag, codec_tag(exp, 0), "{}: codec tag", f.name);
    assert_eq!(
        st.codecpar.sample_rate,
        stream_i64(exp, 0, "sample_rate").unwrap() as i32,
        "{}: sample rate",
        f.name
    );
    assert_eq!(
        st.codecpar.ch_layout.nb_channels,
        stream_i64(exp, 0, "channels").unwrap() as i32,
        "{}: channels",
        f.name
    );
    assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{}: mono mask", f.name);
    assert_eq!(
        stream_field(exp, 0, "channel_layout"),
        Some("mono"),
        "{}: oracle layout",
        f.name
    );
    assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{}: bpcs", f.name);
    assert_eq!(st.codecpar.block_align, 16, "{}: block align", f.name);
    assert_eq!(
        st.codecpar.bit_rate,
        stream_i64(exp, 0, "bit_rate").unwrap(),
        "{}: bit rate",
        f.name
    );
    assert_eq!(st.time_base, stream_time_base(exp, 0), "{}: time base", f.name);
    assert_eq!(st.pts_wrap_bits, 64, "{}: pts wrap bits", f.name);
    assert_eq!(st.start_time, 0, "{}: start time", f.name);
    assert_eq!(
        st.start_time,
        stream_i64(exp, 0, "start_pts").unwrap(),
        "{}: oracle start",
        f.name
    );
    assert_eq!(
        st.duration,
        stream_i64(exp, 0, "duration_ts").unwrap(),
        "{}: duration",
        f.name
    );
    assert_eq!(
        st.nb_frames,
        stream_i64(exp, 0, "nb_frames").unwrap(),
        "{}: nb frames",
        f.name
    );
    for key in ["loop", "reverb", "checksum"] {
        let want = stream_field(exp, 0, &format!("TAG:{key}")).unwrap();
        let got = st
            .metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .unwrap();
        assert_eq!(got, want, "{}: tag {key}", f.name);
    }

    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) if p.size() == 0 => break AVERROR_EOF,
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    assert_eq!(end, AVERROR_EOF, "{}: end", f.name);
    assert_eq!(packets.len(), exp.packets.len(), "{}: packet count", f.name);
    for (idx, (p, rp)) in packets.iter().zip(&exp.packets).enumerate() {
        let label = format!("{} pkt {idx}", f.name);
        assert_eq!(p.stream_index, rp.stream_index, "{label}: stream index");
        assert_eq!(p.size(), rp.size, "{label}: size");
        assert_eq!(p.pos, rp.pos.unwrap(), "{label}: pos");
        assert_eq!(
            p.data(),
            &data[p.pos as usize..p.pos as usize + p.size()],
            "{label}: payload at pos"
        );
        assert_eq!(p.pts, rp.pts.unwrap(), "{label}: pts");
        assert_eq!(p.duration, rp.duration.unwrap(), "{label}: duration");
        // dts and the KEY flag are demux.c's; the raw demuxer leaves them.
        assert_eq!(p.dts, AV_NOPTS_VALUE, "{label}: dts left to demux.c");
        assert_eq!(p.flags & pkt_flag::KEY, 0, "{label}: key left to demux.c");
        assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "{label}: corrupt cleared");
    }
}

/// Demux a CVG byte slice and feed the packets to the muxer, returning the
/// finished file bytes (seekable trailer path).
fn mux_cvg(data: &[u8], muxer: &mut ArgoCvgMuxer) -> Vec<u8> {
    let mut demux = ArgoCvgDemuxer::new();
    let mut dctx = AVFormatContext::new("in.cvg");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut dctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) if p.size() == 0 => break,
            Ok(p) => packets.push(p),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    let mut out = MemoryIo::new_writable();
    let mut mctx = AVFormatContext::new("out.cvg");
    mctx.streams = dctx.streams.clone();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        muxer.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    muxer.write_trailer_seekable(&mut out).unwrap();
    out.into_bytes()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_argo_cvg_demux() {
    let ffprobe = find_tool("ffprobe");
    let tmp = tmpdir();
    for f in fixtures() {
        let data = from_hex(f.hex);
        let exp = expected(&f);
        // Offline: the Rust demuxer vs the recorded ffprobe 9.1 oracle.
        assert_demux(&f, &data, &exp);

        // Live: re-run the real ffprobe 9.1 oracle on the embedded bytes,
        // check it still matches the recording, then check the Rust demuxer
        // against the live output.
        if let Some(ffprobe) = &ffprobe {
            let path = write_tmp(&tmp, f.url, &data);
            let (stdout, rc) = run_ffprobe(ffprobe, &path);
            let live = parse_ffprobe(&stdout, rc);
            assert_expected_eq(f.name, &live, &exp);
            assert_demux(&f, &data, &live);
        }
    }
    if ffprobe.is_none() {
        eprintln!("skip: ffprobe 9.1 not found on PATH (offline oracle only)");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn oracle_argo_cvg_mux_byte_identical() {
    // cvg_basic: default options (loop=0, reverb=1) -> round-trip fixed point.
    let input = from_hex(CVG_BASIC_HEX);
    let reference = from_hex(CVG_BASIC_MUX_HEX);
    let out = mux_cvg(&input, &mut ArgoCvgMuxer::new());
    assert_eq!(out, reference, "default mux output");
    assert_eq!(out, input, "cvg_basic is a round-trip fixed point");

    // cvg_loop: loop=1, reverb=0.
    let input = from_hex(CVG_LOOP_HEX);
    let reference = from_hex(CVG_LOOP_MUX_HEX);
    let mut muxer = ArgoCvgMuxer::new();
    muxer.loop_flag = true;
    muxer.reverb = false;
    let out = mux_cvg(&input, &mut muxer);
    assert_eq!(out, reference, "loop/reverb mux output");
    assert_eq!(out, input, "cvg_loop is a round-trip fixed point");
}

#[test]
fn oracle_argo_cvg_mux_live_ffmpeg() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("skip: ffmpeg 9.1 not found on PATH");
        return;
    };
    let tmp = tmpdir();

    // Default options.
    let input = from_hex(CVG_BASIC_HEX);
    let reference = from_hex(CVG_BASIC_MUX_HEX);
    let src = write_tmp(&tmp, "cvg_basic.cvg", &input);
    let dst = tmp.join("cvg_basic.mux.cvg");
    let rc = run_ffmpeg_mux(&ffmpeg, &src, &dst, &[]);
    assert_eq!(rc, 0, "ffmpeg default mux rc");
    let live = std::fs::read(&dst).unwrap();
    assert_eq!(live, reference, "ffmpeg default mux vs recording");
    assert_eq!(
        mux_cvg(&input, &mut ArgoCvgMuxer::new()),
        live,
        "rust muxer vs ffmpeg default"
    );

    // loop=1, reverb=0.
    let input = from_hex(CVG_LOOP_HEX);
    let reference = from_hex(CVG_LOOP_MUX_HEX);
    let src = write_tmp(&tmp, "cvg_loop.cvg", &input);
    let dst = tmp.join("cvg_loop.mux.cvg");
    let rc = run_ffmpeg_mux(&ffmpeg, &src, &dst, &["-loop", "1", "-reverb", "0"]);
    assert_eq!(rc, 0, "ffmpeg loop mux rc");
    let live = std::fs::read(&dst).unwrap();
    assert_eq!(live, reference, "ffmpeg loop mux vs recording");
    let mut muxer = ArgoCvgMuxer::new();
    muxer.loop_flag = true;
    muxer.reverb = false;
    assert_eq!(
        mux_cvg(&input, &mut muxer),
        live,
        "rust muxer vs ffmpeg loop/reverb"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn argo_cvg_mux_init_checks() {
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    let mut ctx = AVFormatContext::new("x.cvg");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        st.codecpar.sample_rate = 22050;
        st.codecpar.block_align = 16;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
    }
    let mut out = MemoryIo::new_writable();
    let mut muxer = ArgoCvgMuxer::new();
    muxer.write_header(&mut ctx, &mut out).unwrap();

    // Bad channel count.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 22050;
        assert_eq!(
            ArgoCvgMuxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
    }
    // Bad block align.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 8;
        st.codecpar.sample_rate = 22050;
        assert_eq!(
            ArgoCvgMuxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
    }
    // Rate check can be skipped.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 44100;
        assert_eq!(
            ArgoCvgMuxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
        let mut muxer = ArgoCvgMuxer::new();
        muxer.skip_rate_check = true;
        muxer
            .write_header(&mut bad, &mut MemoryIo::new_writable())
            .unwrap();
    }
    // Packet size must be a multiple of block align.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 22050;
        let mut muxer = ArgoCvgMuxer::new();
        let mut out = MemoryIo::new_writable();
        muxer.write_header(&mut bad, &mut out).unwrap();
        assert_eq!(
            muxer.write_packet(&mut bad, &mut out, &AVPacket::new(&[0u8; 17])),
            Err(AVERROR_INVALIDDATA)
        );
    }
}

#[test]
fn argo_cvg_patch_header() {
    let mut buf = from_hex(CVG_BASIC_MUX_HEX);
    let mut ctx = AVFormatContext::new("x.cvg");
    let st = ctx.new_stream();
    st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x4);
    st.codecpar.block_align = 16;
    st.codecpar.sample_rate = 22050;
    let mut muxer = ArgoCvgMuxer::new();
    muxer
        .write_header(&mut ctx, &mut MemoryIo::new_writable())
        .unwrap();
    let old = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    buf[0..4].copy_from_slice(&(old ^ 0xFF).to_le_bytes());
    muxer.patch_header(&mut buf);
    assert_eq!(muxer.size(), 8, "no packets written");
    assert_eq!(&buf[0..4], &8u32.to_le_bytes());
}

#[test]
fn argo_cvg_seek_and_trait_trailer() {
    // read_seek: only pts 0 / stream 0 is accepted; it rewinds the payload.
    let data = from_hex(CVG_BASIC_HEX);
    let mut demux = ArgoCvgDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.cvg");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p0.size(), p0.pts), (512, 0));
    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p1.size(), p1.pts), (512, 0));
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 1, false),
        Err(-22),
        "pts != 0 is EINVAL"
    );

    // OutputFormat trait path (non-seekable AvioWrite): the trailer emits
    // the checksum only; the size field is patched by write_trailer_seekable.
    let mut mctx = AVFormatContext::new("out.cvg");
    let st = mctx.new_stream();
    st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x4);
    st.codecpar.block_align = 16;
    st.codecpar.sample_rate = 22050;
    let mut out = MemoryIo::new_writable();
    let mut muxer = ArgoCvgMuxer::new();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    muxer
        .write_packet(&mut mctx, &mut out, &AVPacket::new(&[1u8; 16]))
        .unwrap();
    muxer.write_trailer(&mut mctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    assert_eq!(bytes.len(), 12 + 16 + 4, "header + payload + checksum");
    assert_eq!(&bytes[0..4], &0u32.to_le_bytes(), "size not patched");
    assert_eq!(muxer.size(), 24);
    assert_eq!(
        u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
        muxer.checksum() + 24
    );
}
