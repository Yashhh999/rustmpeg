//! Oracle tests for `libavcodec/pel_template.c` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! `pel_template.c` is a preprocessor template included by
//! `libavcodec/hpeldsp.c` at `BIT_DEPTH 8` (the only instantiation in the
//! FFmpeg build); it defines the static-inline full-pel block kernels
//! `put_pixels{2,4,8,16}_8_c` / `avg_pixels{2,4,8,16}_8_c` plus the
//! `BIT_DEPTH > 8` `*_16_c` forms. They are not reachable from the
//! `ffmpeg` / `ffprobe` CLI, so the bit-exact oracle is a gcc-compiled C
//! harness that `#include`s the **verbatim** release/9.1
//! `libavcodec/pel_template.c`, `libavcodec/bit_depth_template.c`,
//! `libavcodec/pixels.h`, `libavcodec/rnd_avg.h` and
//! `libavutil/intreadwrite.h` from the pinned 9.1 tree, built with
//! `gcc -O2 -fwrapv`. Only a `main()` is added.
//!
//! The harness enumerates every `(bit_depth, op, width, stride, h, pattern)`
//! case (2 bit depths x {put,avg} x {2,4,8,16} x 3 strides x 4 heights x 4
//! patterns = 768 cases), fills a source and a destination buffer (each with
//! a 16-byte canary tail), calls the C kernel and prints the full buffers as
//! hex:
//!
//! ```text
//! bd op w stride h pat <pixels_hex> <block_hex> <out_hex>
//! ```
//!
//! `block_hex` is the initial destination (the read-modify-write operand for
//! `avg`), `out_hex` is after the call. Comparing the *whole* buffer, canary
//! included, catches any stray write. The transcript is embedded below as
//! [`TRANSCRIPT`]; [`transcript_matches_c_oracle`] replays every line through
//! the Rust port and asserts byte equality. The C `rnd_avg.h` helpers are
//! pinned by [`rnd_avg_known_answers`].
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_ffmpeg_91_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`, skips
//! any binary whose `-version` mentions `rustmpeg` (the workspace's own CLI
//! can shadow the system one), and uses the real 9.1 build for everything the
//! CLI *can* check: version, presence of the `mpeg1video` / `mpeg2video`
//! decoders, a functional animated MPEG-1 / MPEG-2 encode+decode smoke test,
//! and a SIMD-vs-`-cpuflags 0` decode equality check (which forces the scalar
//! C path that the harness replicates). `ffprobe` stream fields are checked
//! on the same elementary stream.
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -std=c11 -I <ffmpeg-9.1> -o harness.exe harness.c
//! ./harness.exe > transcript.txt
//! ```
//!
//! `harness.c` `#include`s the verbatim FFmpeg sources listed above; its case
//! enumeration is frozen in [`TRANSCRIPT`] (no Rust-side enumeration is
//! needed - the hex *is* the input).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::pel_template::{
    avg_pixels16_16_c, avg_pixels16_8_c, avg_pixels2_16_c, avg_pixels2_8_c, avg_pixels4_16_c,
    avg_pixels4_8_c, avg_pixels8_16_c, avg_pixels8_8_c, no_rnd_avg32, no_rnd_avg64,
    put_pixels16_16_c, put_pixels16_8_c, put_pixels2_16_c, put_pixels2_8_c, put_pixels4_16_c,
    put_pixels4_8_c, put_pixels8_16_c, put_pixels8_8_c, rnd_avg32, rnd_avg64,
};

/// Embedded gcc-C-harness transcript (see module docs). 768 data lines.
const TRANSCRIPT: &str = include_str!("pel_template/transcript.txt");

/// Number of data lines in [`TRANSCRIPT`].
const NCASES: usize = 768;

/// Decode a lower-case hex string (the transcript's only encoding).
fn hex_decode(s: &str) -> Vec<u8> {
    // `& 1 == 0` (even length) rather than `% 2 == 0`: clippy suggests
    // `usize::is_multiple_of`, which is not available at the workspace MSRV
    // (rust-version 1.85; stabilised in 1.87).
    assert!(s.len() & 1 == 0, "odd hex length: {s}");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Dispatch a transcript `(bd, op, w)` triple to the Rust kernel.
fn dispatch(bd: u32, op: u32, w: u32) -> fn(&mut [u8], &[u8], isize, i32) {
    match (bd, op, w) {
        (0, 0, 2) => put_pixels2_8_c,
        (0, 0, 4) => put_pixels4_8_c,
        (0, 0, 8) => put_pixels8_8_c,
        (0, 0, 16) => put_pixels16_8_c,
        (0, 1, 2) => avg_pixels2_8_c,
        (0, 1, 4) => avg_pixels4_8_c,
        (0, 1, 8) => avg_pixels8_8_c,
        (0, 1, 16) => avg_pixels16_8_c,
        (1, 0, 2) => put_pixels2_16_c,
        (1, 0, 4) => put_pixels4_16_c,
        (1, 0, 8) => put_pixels8_16_c,
        (1, 0, 16) => put_pixels16_16_c,
        (1, 1, 2) => avg_pixels2_16_c,
        (1, 1, 4) => avg_pixels4_16_c,
        (1, 1, 8) => avg_pixels8_16_c,
        (1, 1, 16) => avg_pixels16_16_c,
        _ => panic!("bad transcript case bd={bd} op={op} w={w}"),
    }
}

/// Replay every embedded C-harness case through the Rust port.
#[test]
fn transcript_matches_c_oracle() {
    let mut n = 0usize;
    for line in TRANSCRIPT.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split(' ');
        let bd: u32 = f.next().unwrap().parse().unwrap();
        let op: u32 = f.next().unwrap().parse().unwrap();
        let w: u32 = f.next().unwrap().parse().unwrap();
        let stride: i32 = f.next().unwrap().parse().unwrap();
        let h: i32 = f.next().unwrap().parse().unwrap();
        let pat: u32 = f.next().unwrap().parse().unwrap();
        let pixels = hex_decode(f.next().unwrap());
        let block = hex_decode(f.next().unwrap());
        let expect = hex_decode(f.next().unwrap());
        assert_eq!(pixels.len(), block.len(), "buffer length mismatch");
        assert_eq!(block.len(), expect.len(), "buffer length mismatch");
        let mut got = block.clone();
        dispatch(bd, op, w)(&mut got, &pixels, stride as isize, h);
        assert_eq!(
            got, expect,
            "bd={bd} op={op} w={w} stride={stride} h={h} pat={pat}"
        );
        n += 1;
    }
    assert_eq!(n, NCASES, "transcript case count");
}

/// The transcript must exercise every kernel, stride, height and pattern.
#[test]
fn transcript_covers_all_kernels() {
    let mut seen = BTreeSet::new();
    let mut strides = BTreeSet::new();
    let mut heights = BTreeSet::new();
    let mut pats = BTreeSet::new();
    for line in TRANSCRIPT.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split(' ');
        let bd: u32 = f.next().unwrap().parse().unwrap();
        let op: u32 = f.next().unwrap().parse().unwrap();
        let w: u32 = f.next().unwrap().parse().unwrap();
        let stride: i32 = f.next().unwrap().parse().unwrap();
        let h: i32 = f.next().unwrap().parse().unwrap();
        let pat: u32 = f.next().unwrap().parse().unwrap();
        seen.insert((bd, op, w));
        strides.insert(stride);
        heights.insert(h);
        pats.insert(pat);
    }
    for bd in 0..2u32 {
        for op in 0..2u32 {
            for w in [2u32, 4, 8, 16] {
                assert!(
                    seen.contains(&(bd, op, w)),
                    "missing kernel bd={bd} op={op} w={w}"
                );
            }
        }
    }
    assert!(heights.contains(&1) && heights.contains(&8), "heights: {heights:?}");
    assert_eq!(pats.len(), 4, "patterns: {pats:?}");
    assert!(strides.len() >= 3, "strides: {strides:?}");
}

/// `rnd_avg.h` known-answer vectors (hand-computed from the C bit trick).
#[test]
fn rnd_avg_known_answers() {
    // Single byte: (a + b + 1) >> 1 / (a + b) >> 1.
    assert_eq!(rnd_avg32(0x0000_0000, 0x0000_0000), 0x0000_0000);
    assert_eq!(rnd_avg32(0x0000_00ff, 0x0000_0000), 0x0000_0080);
    assert_eq!(rnd_avg32(0x0000_00ff, 0x0000_00ff), 0x0000_00ff);
    assert_eq!(rnd_avg32(0x0000_0001, 0x0000_0000), 0x0000_0001);
    assert_eq!(rnd_avg32(0x0000_0002, 0x0000_0000), 0x0000_0001);
    assert_eq!(no_rnd_avg32(0x0000_00ff, 0x0000_0000), 0x0000_007f);
    assert_eq!(no_rnd_avg32(0x0000_0001, 0x0000_0000), 0x0000_0000);
    // Whole-word (no cross-lane carries): 0x01010101 averaged with 0.
    assert_eq!(rnd_avg32(0x0101_0101, 0x0000_0000), 0x0101_0101);
    assert_eq!(no_rnd_avg32(0x0101_0101, 0x0000_0000), 0x0000_0000);
    // Multi-byte: per-byte (a+b+1)>>1 of 0x12345678 / 0x9abcdef0.
    // 0x78,0xf0 -> 0xb4; 0x56,0xde -> 0x9a; 0x34,0xbc -> 0x78; 0x12,0x9a -> 0x56.
    assert_eq!(rnd_avg32(0x1234_5678, 0x9abc_def0), 0x5678_9ab4);
    assert_eq!(no_rnd_avg32(0x1234_5678, 0x9abc_def0), 0x5678_9ab4);
    // 16-bit lanes (rnd_avg64): 0x0001000100010001 averaged with 0.
    assert_eq!(rnd_avg64(0x0001_0001_0001_0001, 0x0000_0000_0000_0000), 0x0001_0001_0001_0001);
    assert_eq!(no_rnd_avg64(0x0001_0001_0001_0001, 0x0000_0000_0000_0000), 0x0000_0000_0000_0000);
    assert_eq!(rnd_avg64(0x0000_0000_0000_00ff, 0x0000_0000_0000_0000), 0x0000_0000_0000_0080);
    assert_eq!(rnd_avg64(0x0000_0000_0000_ffff, 0x0000_0000_0000_ffff), 0x0000_0000_0000_ffff);
}

/// `h <= 0` is a no-op; the destination is left untouched.
#[test]
fn zero_height_is_noop() {
    let mut block = vec![0xAAu8; 64];
    let pixels = vec![0x55u8; 64];
    let before = block.clone();
    put_pixels16_8_c(&mut block, &pixels, 16, 0);
    avg_pixels16_8_c(&mut block, &pixels, 16, 0);
    put_pixels2_8_c(&mut block, &pixels, 16, -3);
    avg_pixels4_16_c(&mut block, &pixels, 16, 0);
    assert_eq!(block, before);
}

/// A negative row offset cannot be addressed by a Rust slice (C would walk
/// the pointer backwards); the port panics instead of reading garbage.
#[test]
fn negative_stride_panics() {
    let mut block = vec![0u8; 64];
    let pixels = vec![0u8; 64];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        put_pixels2_8_c(&mut block, &pixels, -2, 2);
    }));
    assert!(r.is_err(), "negative stride must panic");
}

/// True when a `-version` transcript belongs to the workspace's own CLI
/// rather than a real FFmpeg build.
fn is_rustmpeg(version: &str) -> bool {
    version.to_ascii_lowercase().contains("rustmpeg")
}

fn version_output(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Walk `PATH` for `name` (e.g. `ffmpeg`), skipping `target/` directories
/// and any binary whose `-version` mentions `rustmpeg`.
fn system_oracle(name: &str) -> Option<(PathBuf, String)> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe.as_str());
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            continue;
        }
        if let Some(v) = version_output(&cand).filter(|v| !is_rustmpeg(v)) {
            return Some((cand, v));
        }
    }
    None
}

/// Real-FFmpeg oracle validation (see module docs for why a differential
/// comparison of the Rust port against the CLI is not possible here).
#[test]
fn system_ffmpeg_91_oracle() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    assert!(
        version.contains("9.1"),
        "expected FFmpeg 9.1, got: {version}"
    );

    let decoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&decoders.stdout);
    for c in ["mpeg1video", "mpeg2video"] {
        assert!(
            decoders
                .lines()
                .any(|l| l.split_whitespace().nth(1) == Some(c)),
            "{c} decoder missing from oracle ffmpeg:\n{decoders}"
        );
    }

    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        assert!(
            pv.contains("9.1"),
            "expected FFmpeg 9.1 ffprobe, got: {pv}"
        );
    }

    // Functional smoke test: encode an animated 64x64 MPEG-1 / MPEG-2
    // elementary stream, decode it with the SIMD build and with
    // -cpuflags 0 (which forces the scalar C path the harness replicates);
    // the two decodes must agree bit-exactly. ffprobe stream fields are
    // checked on the same elementary stream.
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_pel_template_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    for (codec, ext, muxer) in [
        ("mpeg1video", "m1v", "mpeg1video"),
        ("mpeg2video", "m2v", "mpeg2video"),
    ] {
        let es = dir.join(format!("in.{ext}"));
        let enc = Command::new(&ffmpeg)
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=25,format=yuv420p",
                "-frames:v",
                "6",
                "-c:v",
                codec,
                "-q:v",
                "2",
                "-f",
                muxer,
            ])
            .arg(&es)
            .output()
            .expect("ffmpeg encode");
        assert!(
            enc.status.success(),
            "encode {codec} failed: {}",
            String::from_utf8_lossy(&enc.stderr)
        );
        assert!(es.metadata().unwrap().len() > 0, "empty {codec} elementary stream");

        if let Some((ffprobe, _)) = system_oracle("ffprobe") {
            let p = Command::new(&ffprobe)
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height",
                    "-of",
                    "default=nw=1",
                ])
                .arg(&es)
                .output()
                .expect("ffprobe");
            assert!(
                p.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&p.stderr)
            );
            let s = String::from_utf8_lossy(&p.stdout);
            assert!(
                s.contains(&format!("codec_name={codec}")),
                "ffprobe codec_name:\n{s}"
            );
            assert!(s.contains("width=64"), "ffprobe width:\n{s}");
            assert!(s.contains("height=64"), "ffprobe height:\n{s}");
        }

        let mut outs = Vec::new();
        for (flag, tag) in [
            (&[][..], "simd"),
            (&["-cpuflags", "0"][..], "c"),
        ] {
            let out = dir.join(format!("out_{codec}_{tag}.yuv"));
            let d = Command::new(&ffmpeg)
                .args(["-y", "-hide_banner", "-loglevel", "error"])
                .args(flag)
                .args(["-i"])
                .arg(&es)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&out)
                .output()
                .expect("ffmpeg decode");
            assert!(
                d.status.success(),
                "decode {codec} ({tag}) failed: {}",
                String::from_utf8_lossy(&d.stderr)
            );
            outs.push(std::fs::read(&out).unwrap());
        }
        let (simd, c) = (&outs[0], &outs[1]);
        assert_eq!(
            simd.len(),
            6 * (64 * 64 + 2 * 32 * 32),
            "yuv420p size ({codec})"
        );
        assert_eq!(simd, c, "SIMD vs -cpuflags 0 decode differ ({codec})");
        assert!(
            simd.iter().any(|&b| b != 0),
            "blank decode ({codec})"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
