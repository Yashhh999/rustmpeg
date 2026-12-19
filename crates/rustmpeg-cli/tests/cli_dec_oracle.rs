//! End-to-end oracle tests for the fftools decoder wrapper
//! (`ffmpeg_dec.c` port): the rustmpeg CLI code and system FFmpeg 9.1 decode
//! the same input and the decoded media is compared.
//!
//! The rustmpeg side runs `parse_commandline` + `transcode::run_transcode`
//! in-process on a worker thread with a large stack so the test does not
//! depend on the host's default thread stack size.
//!
//! Covered decode paths (`DecoderPriv::dec_init` + `decoder_thread`):
//! - FLAC -> WAV: FLAC decoder, PCM encoder, WAV muxer.
//! - Matroska/PCM -> WAV: PCM decoder, PCM encoder, WAV muxer.
//!
//! System `ffmpeg` is located on PATH (skipping our own binary); when it is
//! unavailable the oracle tests print a note and return without failing.

use std::path::{Path, PathBuf};
use std::process::Command;

fn oracle_ffmpeg() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let cand = dir.join(name);
            if !cand.is_file() {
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
            eprintln!("oracle: {}", text.lines().next().unwrap_or("ffmpeg"));
            return Some(cand);
        }
    }
    None
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-dec-{}", std::process::id()));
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

/// Run our CLI in-process (same argv parsing and transcode entry point as
/// the `ffmpeg` binary) on a 64 MiB stack.
fn run_ours(args: &[&str]) -> Result<i32, String> {
    let argv: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    std::thread::Builder::new()
        .name("cli-under-test".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || match rustmpeg_cli::parse_commandline(&argv) {
            rustmpeg_cli::ParseOutcome::Run(cmd) => {
                rustmpeg_cli::transcode::run_transcode(&cmd)
            }
            rustmpeg_cli::ParseOutcome::ExitText(text, code) => {
                print!("{text}");
                Ok(code)
            }
            rustmpeg_cli::ParseOutcome::Error(msg, code) => Err(format!("{msg} (exit {code})")),
        })
        .expect("spawn CLI thread")
        .join()
        .expect("CLI thread panicked")
}

fn replace_last<'a>(args: &[&'a str], new_last: &'a str) -> Vec<&'a str> {
    let mut v = args.to_vec();
    let n = v.len();
    v[n - 1] = new_last;
    v
}

/// Canonical PCM WAV fixture.
fn write_wav(path: &Path, samples: &[i16], rate: u32, channels: u16) {
    let data_len = (samples.len() * 2) as u32;
    let block_align = channels * 2;
    let byte_rate = rate * u32::from(block_align);
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&byte_rate.to_le_bytes());
    b.extend_from_slice(&block_align.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

fn wav_data_payload(data: &[u8]) -> Vec<u8> {
    assert_eq!(&data[0..4], b"RIFF");
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let tag = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if tag == b"data" {
            return data[pos + 8..(pos + 8 + size).min(data.len())].to_vec();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("no data chunk");
}

fn sine_samples(n: usize, rate: u32) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let t = i as f64 / rate as f64;
            ((t * 440.0 * 2.0 * std::f64::consts::PI).sin() * 12000.0) as i16
        })
        .collect()
}

#[test]
fn flac_decode_to_wav_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("flac_to_wav");
    let wav_in = dir.join("in.wav");
    let flac_in = dir.join("in.flac");
    let samples = sine_samples(4000, 44100);
    write_wav(&wav_in, &samples, 44100, 1);

    // Build the FLAC fixture with the oracle so both sides see the same
    // input bytes.
    let r = run(
        &oracle,
        &[
            "-y",
            "-hide_banner",
            "-i",
            wav_in.to_str().unwrap(),
            flac_in.to_str().unwrap(),
        ],
    );
    assert!(
        r.status.success(),
        "oracle fixture creation failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        flac_in.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        ours_out.to_str().unwrap(),
    ];
    run_ours(&args).expect("our ffmpeg failed");
    let r = run(&oracle, &replace_last(&args, oracle_out.to_str().unwrap()));
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let ours = wav_data_payload(&std::fs::read(&ours_out).unwrap());
    let reference = wav_data_payload(&std::fs::read(&oracle_out).unwrap());
    assert_eq!(ours.len(), reference.len(), "decoded PCM length differs");
    assert_eq!(ours, reference, "decoded PCM differs from the oracle");
    // And the samples are the original fixture (lossless chain).
    let expected: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(ours, expected);
}

#[test]
fn matroska_pcm_decode_to_wav_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("mkv_to_wav");
    let wav_in = dir.join("in.wav");
    let mkv_in = dir.join("in.mkv");
    let samples = sine_samples(4000, 44100);
    write_wav(&wav_in, &samples, 44100, 1);

    let r = run(
        &oracle,
        &[
            "-y",
            "-hide_banner",
            "-i",
            wav_in.to_str().unwrap(),
            "-c:a",
            "pcm_s16le",
            mkv_in.to_str().unwrap(),
        ],
    );
    assert!(
        r.status.success(),
        "oracle fixture creation failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        mkv_in.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        ours_out.to_str().unwrap(),
    ];
    run_ours(&args).expect("our ffmpeg failed");
    let r = run(&oracle, &replace_last(&args, oracle_out.to_str().unwrap()));
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let ours = wav_data_payload(&std::fs::read(&ours_out).unwrap());
    let reference = wav_data_payload(&std::fs::read(&oracle_out).unwrap());
    assert_eq!(ours.len(), reference.len(), "decoded PCM length differs");
    assert_eq!(ours, reference, "decoded PCM differs from the oracle");
}

/// The `-fix_sub_duration` decoder path (subtitle buffering and end-time
/// rewrite) is covered by the unit tests in `ffmpeg_dec`; the CLI has no
/// subtitle output stream yet, so there is no end-to-end oracle command.
#[test]
fn fix_sub_duration_documented_limit() {
    eprintln!(
        "fix_sub_duration: unit-tested in rustmpeg_cli::ffmpeg_dec; \
         no CLI subtitle output stream yet"
    );
}
