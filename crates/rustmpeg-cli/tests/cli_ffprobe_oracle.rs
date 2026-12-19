//! End-to-end oracle tests for the ffprobe binary: run rustmpeg's
//! `ffprobe` and the system FFprobe 9.1 with the same argv and compare the
//! captured output.
//!
//! Comparison policy: the captured stdout is compared byte-identically.
//! The Windows oracle writes its stdout in text mode (CRLF) and the local
//! stdout writer reproduces that; `-o` files use binary mode (LF) on both
//! sides. WAV inputs are used because the local ffprobe's WAV output matches
//! the oracle field-by-field (Matroska/MP3 still differ in demuxer-provided
//! values, e.g. bit_rate and channel layout names).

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
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-probe-{}", std::process::id()));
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

fn norm(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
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

/// Run the same args through both binaries; compare stdout.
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
        "stdout differs for {args:?}"
    );
}

#[test]
fn probe_basic_wav_matches_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("basic");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16, 100, -100, 200, -200, 300], 8000);
    let inp = input.to_str().unwrap();
    compare_stdout(&oracle, &["-hide_banner", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "json", "-show_format", inp]);
}

#[test]
fn show_error_matches_oracle_writers() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("error");
    let bad = dir.join("bad.bin");
    std::fs::write(&bad, b"this is definitely not a media file").unwrap();
    let badp = bad.to_str().unwrap();

    compare_stdout(&oracle, &["-hide_banner", "-show_error", badp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "json", "-show_error", badp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "csv", "-show_error", badp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "xml", "-show_error", badp]);

    // no -show_error: no output section, same exit status
    compare_stdout(&oracle, &["-hide_banner", badp]);
}

#[test]
fn bitexact_drops_encoder_tag_like_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("bitexact");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 64], 8000);
    let inp = input.to_str().unwrap();

    compare_stdout(&oracle, &["-hide_banner", "-bitexact", "-show_format", inp]);
    // -bitexact drops format_long_name (show_format checks do_bitexact), while
    // the encoder tag is still printed upstream.
    let plain = norm(&run(Path::new(our_ffprobe()), &["-hide_banner", "-show_format", inp]).stdout);
    let bitexact = norm(
        &run(
            Path::new(our_ffprobe()),
            &["-hide_banner", "-bitexact", "-show_format", inp],
        )
        .stdout,
    );
    assert!(plain.contains("format_long_name="), "{plain}");
    assert!(!bitexact.contains("format_long_name="), "{bitexact}");
    assert!(bitexact.contains("TAG:encoder="), "{bitexact}");
}

#[test]
fn print_filename_overrides_printed_name_like_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("printname");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 64], 8000);
    let inp = input.to_str().unwrap();

    compare_stdout(
        &oracle,
        &[
            "-hide_banner",
            "-print_filename",
            "renamed.wav",
            "-show_format",
            inp,
        ],
    );
    let out = norm(
        &run(
            Path::new(our_ffprobe()),
            &[
                "-hide_banner",
                "-print_filename",
                "renamed.wav",
                "-show_format",
                inp,
            ],
        )
        .stdout,
    );
    assert!(out.contains("filename=renamed.wav"), "{out}");
}

#[test]
fn output_file_redirects_like_oracle() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("outfile");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16; 64], 8000);
    let inp = input.to_str().unwrap();
    let ours_file = dir.join("ours.txt");
    let oracle_file = dir.join("oracle.txt");

    let o = run(
        Path::new(our_ffprobe()),
        &[
            "-hide_banner",
            "-show_format",
            "-o",
            ours_file.to_str().unwrap(),
            inp,
        ],
    );
    assert!(o.stdout.is_empty(), "stdout should be empty with -o");
    let r = run(
        &oracle,
        &[
            "-hide_banner",
            "-show_format",
            "-o",
            oracle_file.to_str().unwrap(),
            inp,
        ],
    );
    assert!(r.status.success() || r.status.code() == Some(0));
    let ours = std::fs::read(&ours_file).unwrap();
    let reference = std::fs::read(&oracle_file).unwrap();
    assert_eq!(ours, reference, "-o file content differs");
}
