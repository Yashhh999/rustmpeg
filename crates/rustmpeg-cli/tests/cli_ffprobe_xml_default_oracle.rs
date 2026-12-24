//! End-to-end oracle tests for the `xml` and `default` output writers (the
//! literal `avtextformat.c` + `tf_xml.c` / `tf_default.c` ports wired into
//! ffprobe).
//!
//! Comparison policy: captured stdout bytes and exit status are compared
//! byte-identically against system ffprobe 9.1 on WAV inputs (the container
//! whose probed fields the local ffprobe reproduces exactly) plus the
//! embedded AAC/Matroska fixture for packet side data.

use std::path::{Path, PathBuf};
use std::process::Command;

fn oracle_ffprobe() -> Option<PathBuf> {
    let our = std::fs::canonicalize(our_ffprobe()).ok();
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            if std::fs::canonicalize(&cand).ok() == our {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            if !out.status.success() {
                continue;
            }
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("rustmpeg") {
                continue;
            }
            eprintln!("oracle: {}", text.lines().next().unwrap_or("ffprobe"));
            return Some(cand);
        }
    }
    None
}

fn our_ffprobe() -> &'static str {
    env!("CARGO_BIN_EXE_ffprobe")
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-xmldef-{}", std::process::id()));
    let dir = dir.join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(exe: &Path, args: &[&str]) -> std::process::Output {
    Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()))
}

fn write_wav(path: &Path, samples: &[i16], rate: u32) {
    let data_len = (samples.len() * 2) as u32;
    // LIST/INFO with ISFT (-> encoder tag), like the oracle muxer writes.
    let encoder = b"Lavf63.16.100\0";
    let mut list = Vec::new();
    list.extend_from_slice(b"INFO");
    list.extend_from_slice(b"ISFT");
    list.extend_from_slice(&(encoder.len() as u32).to_le_bytes());
    list.extend_from_slice(encoder);
    if encoder.len() % 2 == 1 {
        list.push(0);
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len + 8 + list.len() as u32).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&s.to_le_bytes());
    }
    b.extend_from_slice(b"LIST");
    b.extend_from_slice(&(list.len() as u32).to_le_bytes());
    b.extend_from_slice(&list);
    std::fs::write(path, b).unwrap();
}

/// Run the same args through both binaries; compare raw stdout bytes and
/// exit code.
fn compare_stdout(oracle: &Path, args: &[&str]) {
    let o = run(Path::new(our_ffprobe()), args);
    let r = run(oracle, args);
    assert_eq!(
        o.status.code(),
        r.status.code(),
        "exit status differs for {args:?}: ours {:?} oracle {:?}\nours stderr: {}\noracle stderr: {}",
        o.status.code(),
        r.status.code(),
        String::from_utf8_lossy(&o.stderr),
        String::from_utf8_lossy(&r.stderr),
    );
    assert_eq!(
        o.stdout,
        r.stdout,
        "stdout differs for {args:?}\nours:\n{}\noracle:\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&r.stdout),
    );
}

fn wav_input(dir: &Path) -> String {
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16, 100, -100, 200, -200, 300], 8000);
    input.to_str().unwrap().to_string()
}

fn unhex(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16).expect("hex digit");
        let lo = (bytes[i + 1] as char).to_digit(16).expect("hex digit");
        out.push((hi * 16 + lo) as u8);
        i += 2;
    }
    out
}

#[test]
fn xml_streams_format_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("xml");
    let inp = wav_input(&dir);

    for of in [
        "xml",
        "xml=fully_qualified=1",
        "xml=q=1",
        "xml=xsd_strict=1",
        "xml=x=1",
        "xml=fully_qualified=0",
    ] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_streams", &inp]);
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_format", &inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_streams", "-show_format", &inp],
        );
    }
}

#[test]
fn xml_packets_frames_and_entries_match_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("xml_packets");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 800], 8000);
    let inp = input.to_str().unwrap();

    for of in ["xml", "xml=fully_qualified=1"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_packets", inp]);
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_frames", inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_packets", "-show_frames", inp],
        );
        compare_stdout(
            &oracle,
            &[
                "-hide_banner",
                "-of",
                of,
                "-show_streams",
                "-show_packets",
                "-show_format",
                inp,
            ],
        );
        for entries in [
            "format",
            "format_tags",
            "format=filename,duration",
            "stream",
            "stream=codec_name,sample_rate",
            "stream_tags",
            "stream_disposition",
            "packet=pts,dts",
            "frame=pts,media_type",
            "packets",
            "stream=codec_name:format=format_name",
        ] {
            compare_stdout(
                &oracle,
                &["-hide_banner", "-of", of, "-show_entries", entries, inp],
            );
        }
    }
}

#[test]
fn xml_packet_side_data_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("xml_sidedata");
    let input = dir.join("aac.mka");
    let hex = include_str!("fixtures/aac_skip_samples.mka.hex");
    std::fs::write(&input, unhex(hex.trim())).unwrap();
    let inp = input.to_str().unwrap();

    for of in ["xml", "xml=fully_qualified=1"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_packets", inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_entries", "packet_side_data", inp],
        );
        compare_stdout(
            &oracle,
            &[
                "-hide_banner",
                "-of",
                of,
                "-show_entries",
                "packet_side_data=skip_samples,side_data_type",
                inp,
            ],
        );
    }
}

#[test]
fn default_streams_format_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("default");
    let inp = wav_input(&dir);

    for of in [
        "default",
        "default=noprint_wrappers=1",
        "default=nw=1",
        "default=nokey=1",
        "default=nk=1",
        "default=nw=1:nk=1",
    ] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_streams", &inp]);
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_format", &inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_streams", "-show_format", &inp],
        );
    }
}

#[test]
fn default_packets_frames_and_entries_match_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("default_packets");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 800], 8000);
    let inp = input.to_str().unwrap();

    for of in ["default", "default=noprint_wrappers=1", "default=nokey=1"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_packets", inp]);
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_frames", inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_packets", "-show_frames", inp],
        );
        compare_stdout(
            &oracle,
            &[
                "-hide_banner",
                "-of",
                of,
                "-show_streams",
                "-show_packets",
                "-show_format",
                inp,
            ],
        );
        for entries in [
            "format",
            "format_tags",
            "format=filename,duration",
            "stream",
            "stream=codec_name,sample_rate",
            "stream_tags",
            "stream_disposition",
            "packet=pts,dts",
            "frame=pts,media_type",
            "packets",
            "stream=codec_name:format=format_name",
        ] {
            compare_stdout(
                &oracle,
                &["-hide_banner", "-of", of, "-show_entries", entries, inp],
            );
        }
    }
}

#[test]
fn xml_and_default_show_error_match_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("error");
    let bad = dir.join("bad.bin");
    std::fs::write(&bad, b"this is definitely not a media file").unwrap();
    let badp = bad.to_str().unwrap();
    let missing = dir.join("missing.wav");
    let missingp = missing.to_str().unwrap();

    for of in [
        "xml",
        "xml=fully_qualified=1",
        "xml=xsd_strict=1",
        "default",
        "default=noprint_wrappers=1",
        "default=nokey=1",
    ] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_error", badp]);
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_error", missingp]);
    }
}

#[test]
fn xml_and_default_no_show_sections_match_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("noshow");
    let inp = wav_input(&dir);
    for of in ["xml", "xml=fully_qualified=1", "default", "default=nw=1", "default=nk=1"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, &inp]);
    }
}

#[test]
fn invalid_xml_and_default_formatter_options_are_errors() {
    let dir = scratch_dir("badopt");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 8], 8000);
    let inp = input.to_str().unwrap();
    for (spec, key) in [
        ("xml=bogus=1", "bogus"),
        ("xml=q=maybe", "q"),
        ("default=bogus=1", "bogus"),
        ("default=nw=maybe", "nw"),
    ] {
        let out = run(
            Path::new(our_ffprobe()),
            &["-hide_banner", "-of", spec, "-show_format", inp],
        );
        assert_eq!(out.status.code(), Some(1), "spec {spec}");
        assert!(out.stdout.is_empty(), "spec {spec}: {}", String::from_utf8_lossy(&out.stdout));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(key), "spec {spec}: stderr {err}");
    }
}
