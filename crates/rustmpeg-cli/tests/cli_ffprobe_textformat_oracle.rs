//! End-to-end oracle tests for the `json`, `compact`, `csv` and `ini`
//! output writers (the literal `avtextformat.c` + `tf_json.c` /
//! `tf_compact.c` / `tf_ini.c` ports wired into ffprobe).
//!
//! Comparison policy: captured stdout is compared byte-identically against
//! system ffprobe 9.1 on WAV inputs (the container whose probed fields the
//! local ffprobe reproduces exactly) plus the embedded AAC/Matroska fixture
//! for packet side data. `-o` output is not used here; the existing
//! cli_ffprobe_oracle test covers the binary/text-mode split.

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
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-tf-{}", std::process::id()));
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

/// Run the same args through both binaries; compare stdout and exit code.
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
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&r.stdout),
        "stdout differs for {args:?}"
    );
}

fn wav_input(dir: &Path) -> String {
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16, 100, -100, 200, -200, 300], 8000);
    input.to_str().unwrap().to_string()
}

#[test]
fn json_streams_format_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("json");
    let inp = wav_input(&dir);

    compare_stdout(&oracle, &["-hide_banner", "-of", "json", "-show_streams", &inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "json", "-show_format", &inp]);
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "json", "-show_streams", "-show_format", &inp],
    );
    // the compact formatter option
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "json=compact=1", "-show_streams", "-show_format", &inp],
    );
}

#[test]
fn compact_streams_format_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("compact");
    let inp = wav_input(&dir);

    compare_stdout(&oracle, &["-hide_banner", "-of", "compact", "-show_streams", &inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "compact", "-show_format", &inp]);
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "compact", "-show_streams", "-show_format", &inp],
    );
    // formatter options: separator, no keys, no section prefix, escaping
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "compact=s=_", "-show_streams", &inp],
    );
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "compact=p=0:nk=1", "-show_format", &inp],
    );
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "compact=e=csv", "-show_format", &inp],
    );
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "compact=e=none", "-show_format", &inp],
    );
    // csv shares the compact context; its options now reach the port too
    compare_stdout(&oracle, &["-hide_banner", "-of", "csv=p=0", "-show_streams", &inp]);
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "csv=s=;:nk=0", "-show_format", &inp],
    );
}

#[test]
fn ini_streams_format_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("ini");
    let inp = wav_input(&dir);

    compare_stdout(&oracle, &["-hide_banner", "-of", "ini", "-show_streams", &inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "ini", "-show_format", &inp]);
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "ini", "-show_streams", "-show_format", &inp],
    );
    compare_stdout(
        &oracle,
        &["-hide_banner", "-of", "ini=hierarchical=0", "-show_streams", &inp],
    );
}

#[test]
fn textformat_packets_and_frames_match_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("packets");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 800], 8000);
    let inp = input.to_str().unwrap();

    for of in ["json", "json=compact=1", "compact", "ini", "csv"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_packets", inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_packets", "-show_frames", inp],
        );
        // upstream prints packets/frames before streams and format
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
    }
}

#[test]
fn textformat_show_entries_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("entries");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 64], 8000);
    let inp = input.to_str().unwrap();

    for of in ["json", "compact", "ini", "csv"] {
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

/// Packet side data drives the nested side_data_list/side_data sections,
/// whose type string ("Skip Samples") is normalized into the compact/ini
/// section prefixes.
#[test]
fn textformat_packet_side_data_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("sidedata");
    let input = dir.join("aac.mka");
    let hex = include_str!("fixtures/aac_skip_samples.mka.hex");
    std::fs::write(&input, unhex(hex.trim())).unwrap();
    let inp = input.to_str().unwrap();

    for of in ["json", "compact", "ini", "flat"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_packets", inp]);
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_entries", "packet_side_data", inp],
        );
    }
}

#[test]
fn textformat_show_error_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("error");
    let bad = dir.join("bad.bin");
    std::fs::write(&bad, b"this is definitely not a media file").unwrap();
    let badp = bad.to_str().unwrap();

    for of in ["json", "compact", "ini", "csv", "flat"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, "-show_error", badp]);
    }

    let missing = dir.join("missing.wav");
    for of in ["json", "compact", "ini", "csv"] {
        compare_stdout(
            &oracle,
            &["-hide_banner", "-of", of, "-show_error", missing.to_str().unwrap()],
        );
    }
}

#[test]
fn textformat_no_show_sections_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("noshow");
    let inp = wav_input(&dir);
    // No -show_*: the root section alone decides what is emitted (ini always
    // prints its header, json an empty object, compact/csv nothing).
    for of in ["json", "compact", "ini", "csv"] {
        compare_stdout(&oracle, &["-hide_banner", "-of", of, &inp]);
    }
}

#[test]
fn textformat_invalid_formatter_option_is_an_error() {
    let dir = scratch_dir("badopt");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 8], 8000);
    for spec in ["compact=bogus=1", "compact=s=ab", "compact=e=bogus", "ini=bogus=1"] {
        let out = run(
            Path::new(our_ffprobe()),
            &["-hide_banner", "-of", spec, "-show_format", input.to_str().unwrap()],
        );
        assert_eq!(out.status.code(), Some(1), "spec {spec}");
        assert!(out.stdout.is_empty(), "spec {spec}: {}", String::from_utf8_lossy(&out.stdout));
        assert!(!out.stderr.is_empty(), "spec {spec}");
    }
}
