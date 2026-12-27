#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
//! Oracle tests for `libavcodec/file_open.c` (FFmpeg release/9.1).
//!
//! Upstream `libavcodec/file_open.c` is a one-line translation unit:
//!
//! ```c
//! #include "libavutil/file_open.c"
//! ```
//!
//! so the port under test is the literal `libavutil/file_open.c` port in
//! `rustmpeg_codecs_video::file_open` (`avpriv_open`, `avpriv_fopen_utf8`,
//! `avpriv_tempfile`, `file_log_ctx`, `fopen_access`).
//!
//! # Oracles
//!
//! 1. **Compiled-C oracle (hex fixtures).** A C harness (`oracle.c`, gcc
//!    MSYS2 ucrt64) compiles the real C control flow: `avpriv_fopen_utf8`'s
//!    mode switch verbatim, and `open()` with the POSIX-style flag bits
//!    (`O_CREAT=0100`, `O_EXCL=0200`, `O_TRUNC=01000`, `O_APPEND=02000`)
//!    mapped onto the host's native flags. Its stdout is parsed into
//!    `MODE_TABLE_HEX` (29 cases), `FLAG_TABLE_HEX` (28 cases) and
//!    `FILE_CONTENT_HEX` (512 deterministic bytes). The Rust port must
//!    reproduce the C compiler's output exactly.
//! 2. **Differential vs the parallel port.** `rustmpeg_util::file_open` is the
//!    libavutil-side port of the same C text; a scripted sequence of opens is
//!    run through both and the observable logs must be identical.
//! 3. **Live ffmpeg/ffprobe 9.1.** When a system `ffmpeg`/`ffprobe` is on
//!    `PATH` (candidates whose `-version` mentions "rustmpeg" are skipped,
//!    `ORACLE_FFMPEG`/`ORACLE_FFPROBE` override), the port round-trips a
//!    real raw YUV420P file and the result is hashed by the real binary.
//!
//! # Documented limits
//!
//! * `open(O_RDONLY|O_TRUNC)` is platform-dependent in C: MSVCRT rejects the
//!   flag combination with `EINVAL`, while Linux truncates (or returns
//!   `ENOENT` for a missing file). The port follows `OpenOptions`' native
//!   `EINVAL`, matching MSVCRT and `rustmpeg-util`'s parallel port.
//! * `avpriv_tempfile`'s random `XXXXXX` suffix is not reproducible (C's is
//!   random too); the differential test normalizes it to length + charset.
//! * The C `void *log_ctx` parent-log-context pointer is dropped (no opaque
//!   log context in safe Rust).
//! * `O_RDONLY|O_CREAT` is performed as create-then-reopen (`OpenOptions`
//!   cannot express read-only + create), so it is not atomic; C's single
//!   `open()` is. The differential test does not exercise the (C-undefined
//!   for a read-only fd) write-through-read-only case.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_util::error::averror;
use rustmpeg_util::file_open as util_file_open;

/// Hex fixture: repeated `[u8 len][mode bytes][i32 access LE][u8 ok]`.
/// `access` is the `O_*` bitmask the C switch computes; `ok = 1` means the C
/// function proceeds to `open()`, `ok = 0` means `NULL` + `EINVAL`.
const MODE_TABLE_HEX: &str = "
01720000000001027262000000000102722b020000000103722b6202000000010372622b020000000103722b2b020000
000104722b622b020000000103726262000000000101774102000001027762410200000102772b42020000010377622b
420200000103772b62420200000101614104000001026162410400000102612b42040000010361622b42040000010361
2b62420400000100ffffffff000178ffffffff0002727affffffff00027277ffffffff00027272ffffffff00027777ff
ffffff00012bffffffff000152ffffffff00027220ffffffff000372c3a9ffffffff00037200780000000001
";

/// Hex fixture: repeated `[i32 flags LE][i32 expected_err LE]`.
/// `expected_err == 0` means `avpriv_open` succeeds; otherwise it is the
/// `AVERROR(errno)`. The file is removed before every case.
const FLAG_TABLE_HEX: &str = "
00000000feffffff01000000feffffff02000000feffffff03000000eaffffff40000000000000004202000000000000
c10000000000000002040000feffffff01040000feffffff00040000feffffffc2020000000000004000000000000000
00020000eaffffff80000000feffffffffffff7feaffffffffffffffeaffffff01000000feffffff02000000feffffff
c200000000000000c0000000000000004100000000000000420000000000000041020000000000004002000000000000
00020000eaffffff400200000000000080020000eaffffffc002000000000000
";

/// Hex fixture: 512 deterministic bytes (LCG, no randomness).
const FILE_CONTENT_HEX: &str = "
71471d94ec8993c744bcd8cfcb3cc5a66819a8e6caa4e23b69bd418941da1edc4ed83613c682494c19e2740ea94a4f39
4920c6ae776db8be592551547a3428e1414d180a3571de14f241770bea0537b5dd78a93a16592a906bb244a8f2e6cb5a
837eba11f2b0cb3609b3d85e48c5f4325cf848225fc0afc9d53e111e624a80604d4314c0b59687cb950f8f9e79e2ffc8
fd789cfd0afbc080d0a0b14e83b7be0bd5741fae367b8aebce2d956336b5cf8efad19c64cf60d4ce95b01bd00b85fe73
54e9d2732db74dadebe5e1473794dc9d8ad941ef664964cb5a47473bb30db7af027b26a952a2472b26106ce035d99f0c
e46a8235870de78f583b2e2833a562d8170112e65d95f17ab6842dc7e6dc8ff5425b57cfea04d531c766c72f43a77606
cb538fc306e7c2b5d21b1c9403f3256eda84b9554787a7cadf9f0be79b6a6b50564994d804f033f2b3ac32de4477d88f
e6be9f5e56ecd471d7bef1e9f346bacff0bc1abc1108bb4a9210673e61c121729cdf0283ce8dd540e99c72cd0393db9a
d1821808e487d2d5a51db14b1128772d35c1d95c69c1214c4c0f852b83aa44cb3075865334c6f1aa25ad0b9f0e0452d8
e93b1d81dde031b038f1229a2be27078476c5d37bb1b8fe24a966ad00fad2b8df125c589e4437c82e41942b3b292d4ba
4d3f944a2fe025954db2c976cb7c7a628357c90d34407adb8a5fdd0dd214eaa8
";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Decode a hex fixture, ignoring ASCII whitespace (the constants are wrapped
/// at 96 columns for readability).
fn hex_bytes(s: &str) -> Vec<u8> {
    let nibbles: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| {
            (b as char)
                .to_digit(16)
                .unwrap_or_else(|| panic!("bad hex digit {b}")) as u8
        })
        .collect();
    assert_eq!(nibbles.len() % 2, 0, "odd hex length");
    nibbles
        .chunks(2)
        .map(|p| (p[0] << 4) | p[1])
        .collect()
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_video_file_open_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool. Cargo prepends the workspace `target/debug`
/// to `PATH`, so candidates whose `-version` mentions "rustmpeg" are skipped.
/// `ORACLE_FFMPEG` / `ORACLE_FFPROBE` override the search.
fn system_bin(name: &str, env_override: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env_override) {
        let p = PathBuf::from(p);
        if version_text(&p).is_some() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

fn res<T>(r: &Result<T, i32>) -> String {
    match r {
        Ok(_) => "ok".to_string(),
        Err(e) => format!("err({e})"),
    }
}

// ---------------------------------------------------------------------------
// hex fixtures -> C control flow
// ---------------------------------------------------------------------------

#[test]
fn file_open_mode_table_from_hex() {
    let bytes = hex_bytes(MODE_TABLE_HEX);
    let mut i = 0;
    let mut cases = 0;
    while i < bytes.len() {
        let len = usize::from(bytes[i]);
        i += 1;
        let mode = String::from_utf8_lossy(&bytes[i..i + len]).into_owned();
        i += len;
        let access = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        i += 4;
        let ok = bytes[i] != 0;
        i += 1;
        cases += 1;
        match rustmpeg_codecs_video::file_open::fopen_access(&mode) {
            Ok(got) => {
                assert!(ok, "mode {mode:?} should be rejected");
                assert_eq!(got, access, "mode {mode:?} access bits");
            }
            Err(got) => {
                assert!(!ok, "mode {mode:?} should be accepted");
                assert_eq!(
                    got,
                    averror(rustmpeg_codecs_video::file_open::EINVAL),
                    "mode {mode:?} error"
                );
            }
        }
    }
    assert_eq!(cases, 29, "fixture case count");
}

#[test]
fn file_open_flag_table_from_hex() {
    let dir = scratch_dir("flags");
    let path = dir.join("flag.tmp");
    let path_s = path.to_str().unwrap().to_string();
    let bytes = hex_bytes(FLAG_TABLE_HEX);
    let mut i = 0;
    let mut cases = 0;
    while i < bytes.len() {
        let flags = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        i += 4;
        let expected = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        i += 4;
        cases += 1;
        let _ = std::fs::remove_file(&path);
        let got = rustmpeg_codecs_video::file_open::avpriv_open(&path_s, flags, 0o666)
            .map(|_| 0)
            .unwrap_or_else(|e| e);
        assert_eq!(got, expected, "flags {flags:#x}");
    }
    assert_eq!(cases, 28, "fixture case count");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_open_content_roundtrip_hex() {
    let content = hex_bytes(FILE_CONTENT_HEX);
    assert_eq!(content.len(), 512);
    let dir = scratch_dir("content");
    let path = dir.join("content.bin");
    let path_s = path.to_str().unwrap().to_string();

    let mut f = rustmpeg_codecs_video::file_open::avpriv_open(
        &path_s,
        rustmpeg_codecs_video::file_open::O_RDWR
            | rustmpeg_codecs_video::file_open::O_CREAT
            | rustmpeg_codecs_video::file_open::O_TRUNC,
        0o666,
    )
    .expect("create");
    f.write_all(&content).unwrap();
    drop(f);

    let mut f =
        rustmpeg_codecs_video::file_open::avpriv_fopen_utf8(&path_s, "rb").expect("reopen");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();
    assert_eq!(buf, content, "byte-exact round-trip");

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// differential vs rustmpeg-util's parallel port of the same C text
// ---------------------------------------------------------------------------

type OpenFn = fn(&str, i32, u32) -> Result<File, i32>;
type FopenFn = fn(&str, &str) -> Result<File, i32>;
type TempfileFn = fn(&str, i32) -> Result<(File, PathBuf), i32>;

fn scripted_run(open: OpenFn, fopen: FopenFn, tempfile: TempfileFn, dir: &Path) -> Vec<String> {
    let mut log = Vec::new();
    let path = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX);
    let bytes = |p: &Path| std::fs::read(p).unwrap_or_default();

    // "w": create + truncate.
    let r = fopen(&path("a.tmp"), "w");
    log.push(format!("fopen w -> {}", res(&r)));
    if let Ok(mut f) = r {
        f.write_all(b"hello\n").unwrap();
    }
    log.push(format!("a.tmp size {}", size(&dir.join("a.tmp"))));

    // "r": read back.
    let r = fopen(&path("a.tmp"), "r");
    log.push(format!("fopen r -> {}", res(&r)));
    if let Ok(mut f) = r {
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).unwrap();
        log.push(format!("a.tmp content {:?}", buf));
    }

    // "a": append.
    let r = fopen(&path("a.tmp"), "a");
    log.push(format!("fopen a -> {}", res(&r)));
    if let Ok(mut f) = r {
        f.write_all(b"world\n").unwrap();
    }
    log.push(format!("a.tmp size {}", size(&dir.join("a.tmp"))));

    // "r+": read then overwrite in place.
    let r = fopen(&path("a.tmp"), "r+");
    log.push(format!("fopen r+ -> {}", res(&r)));
    if let Ok(mut f) = r {
        let mut head = [0u8; 5];
        let n = f.read(&mut head).unwrap();
        log.push(format!("r+ read {} {:?}", n, &head[..n]));
        f.write_all(b"HELLO").unwrap();
    }
    log.push(format!("a.tmp content {:?}", bytes(&dir.join("a.tmp"))));

    // O_RDWR|O_CREAT|O_TRUNC.
    let r = open(
        &path("b.tmp"),
        util_file_open::O_RDWR | util_file_open::O_CREAT | util_file_open::O_TRUNC,
        0o666,
    );
    log.push(format!("open rdwr|creat|trunc -> {}", res(&r)));
    if let Ok(mut f) = r {
        f.write_all(b"trunc").unwrap();
    }
    log.push(format!("b.tmp size {}", size(&dir.join("b.tmp"))));

    // O_RDONLY.
    let r = open(&path("b.tmp"), util_file_open::O_RDONLY, 0);
    log.push(format!("open rdonly -> {}", res(&r)));
    if let Ok(mut f) = r {
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).unwrap();
        log.push(format!("b.tmp content {:?}", buf));
    }

    // O_WRONLY|O_APPEND.
    let r = open(
        &path("b.tmp"),
        util_file_open::O_WRONLY | util_file_open::O_APPEND,
        0,
    );
    log.push(format!("open wronly|append -> {}", res(&r)));
    if let Ok(mut f) = r {
        f.write_all(b"!").unwrap();
    }
    log.push(format!("b.tmp content {:?}", bytes(&dir.join("b.tmp"))));

    // O_RDONLY|O_CREAT on a fresh path.
    let r = open(
        &path("c.tmp"),
        util_file_open::O_RDONLY | util_file_open::O_CREAT,
        0o666,
    );
    log.push(format!("open rdonly|creat -> {}", res(&r)));
    log.push(format!("c.tmp exists {}", dir.join("c.tmp").exists()));

    // O_WRONLY|O_CREAT|O_EXCL on an existing path.
    let r = open(
        &path("c.tmp"),
        util_file_open::O_WRONLY | util_file_open::O_CREAT | util_file_open::O_EXCL,
        0o666,
    );
    log.push(format!("open excl existing -> {}", res(&r)));

    // Missing path without O_CREAT.
    let r = open(&path("missing.tmp"), util_file_open::O_RDONLY, 0);
    log.push(format!("open missing -> {}", res(&r)));

    // O_ACCMODE == 3.
    let r = open(&path("b.tmp"), 3, 0);
    log.push(format!("open flags 3 -> {}", res(&r)));

    // Mode-string rejections and acceptances.
    for m in ["x", "", "rz", "rw", "+", "r++", "wb", "a+b", "rb"] {
        let r = fopen(&path("a.tmp"), m);
        log.push(format!("fopen {m:?} -> {}", res(&r)));
    }

    // Temp file: normalize the random suffix.
    match tempfile("diff", 0) {
        Ok((f, name)) => {
            let stem = name.file_name().unwrap().to_str().unwrap();
            let suffix = &stem["diff".len()..];
            log.push(format!(
                "tempfile ok len {} alnum {}",
                suffix.len(),
                suffix.chars().all(|c| c.is_ascii_alphanumeric())
            ));
            drop(f);
            std::fs::remove_file(&name).unwrap();
        }
        Err(e) => log.push(format!("tempfile err {e}")),
    }

    log
}

#[test]
fn file_open_matches_util_port() {
    let dir_a = scratch_dir("diff_a");
    let dir_b = scratch_dir("diff_b");
    let mine = scripted_run(
        rustmpeg_codecs_video::file_open::avpriv_open,
        rustmpeg_codecs_video::file_open::avpriv_fopen_utf8,
        rustmpeg_codecs_video::file_open::avpriv_tempfile,
        &dir_a,
    );
    let theirs = scripted_run(
        util_file_open::avpriv_open,
        util_file_open::avpriv_fopen_utf8,
        util_file_open::avpriv_tempfile,
        &dir_b,
    );
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
    assert_eq!(
        mine, theirs,
        "port diverged from rustmpeg-util's parallel port"
    );
}

// ---------------------------------------------------------------------------
// tempfile properties
// ---------------------------------------------------------------------------

#[test]
fn file_open_tempfile_properties() {
    let (mut file, name) =
        rustmpeg_codecs_video::file_open::avpriv_tempfile("w190", 0).expect("tempfile");
    assert!(name.exists());
    assert!(
        name.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("w190")
    );
    let (file2, name2) =
        rustmpeg_codecs_video::file_open::avpriv_tempfile("w190", 0).expect("tempfile 2");
    assert_ne!(name, name2);
    assert!(file2.metadata().unwrap().is_file());
    file.write_all(b"tempfile\n").unwrap();
    drop(file);
    assert_eq!(std::fs::read(&name).unwrap(), b"tempfile\n");
    drop(file2);
    std::fs::remove_file(&name).unwrap();
    std::fs::remove_file(&name2).unwrap();
}

// ---------------------------------------------------------------------------
// live system ffmpeg / ffprobe oracle
// ---------------------------------------------------------------------------

fn ffmpeg_generate_raw(ffmpeg: &Path, out: &Path) {
    let out = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32:rate=1",
            "-frames:v",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
        ])
        .arg(out)
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle ffmpeg generate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn ffmpeg_framemd5(ffmpeg: &Path, raw: &Path) -> Vec<String> {
    let out = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-video_size",
            "32x32",
            "-i",
        ])
        .arg(raw)
        .args(["-f", "framemd5", "-"])
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle ffmpeg framemd5 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(str::to_string)
        .collect()
}

fn ffprobe_stream_entries(ffprobe: &Path, raw: &Path) -> Vec<String> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            "32x32",
            "-show_entries",
            "stream=width,height,pix_fmt",
            "-of",
            "default=nw=1",
        ])
        .arg(raw)
        .output()
        .expect("spawn oracle ffprobe");
    assert!(
        out.status.success(),
        "oracle ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

/// The port reads a real ffmpeg-written raw YUV420P file, writes it back
/// byte-exactly, and the real ffmpeg hashes both files identically.
#[test]
fn live_ffmpeg_rawvideo_roundtrip() {
    let Some(ffmpeg) = system_bin("ffmpeg", "ORACLE_FFMPEG") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let dir = scratch_dir("live");
    let ref_path = dir.join("ref.yuv");
    let port_path = dir.join("port.yuv");
    ffmpeg_generate_raw(&ffmpeg, &ref_path);

    let mut f =
        rustmpeg_codecs_video::file_open::avpriv_fopen_utf8(ref_path.to_str().unwrap(), "rb")
            .expect("port read ref");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();
    drop(f);
    assert_eq!(buf.len(), 4608, "3 frames of 32x32 yuv420p");

    let mut f = rustmpeg_codecs_video::file_open::avpriv_open(
        port_path.to_str().unwrap(),
        rustmpeg_codecs_video::file_open::O_RDWR
            | rustmpeg_codecs_video::file_open::O_CREAT
            | rustmpeg_codecs_video::file_open::O_TRUNC,
        0o666,
    )
    .expect("port write port");
    f.write_all(&buf).unwrap();
    drop(f);
    assert_eq!(
        std::fs::read(&port_path).unwrap(),
        std::fs::read(&ref_path).unwrap()
    );

    let ref_hashes = ffmpeg_framemd5(&ffmpeg, &ref_path);
    let port_hashes = ffmpeg_framemd5(&ffmpeg, &port_path);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(ref_hashes.len(), 3, "3 frames");
    assert_eq!(
        port_hashes, ref_hashes,
        "framemd5 mismatch (oracle ffmpeg vs Rust port)"
    );
}

/// The port hands an `avpriv_tempfile()` file to the real ffmpeg.
#[test]
fn live_ffmpeg_tempfile_interop() {
    let Some(ffmpeg) = system_bin("ffmpeg", "ORACLE_FFMPEG") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let dir = scratch_dir("live_tmp");
    let ref_path = dir.join("ref.yuv");
    ffmpeg_generate_raw(&ffmpeg, &ref_path);

    let (mut tf, tf_name) =
        rustmpeg_codecs_video::file_open::avpriv_tempfile("rustmpeg_oracle_", 0)
            .expect("tempfile");
    let mut f =
        rustmpeg_codecs_video::file_open::avpriv_fopen_utf8(ref_path.to_str().unwrap(), "rb")
            .expect("port read ref");
    std::io::copy(&mut f, &mut tf).unwrap();
    drop(f);
    drop(tf);

    let ref_hashes = ffmpeg_framemd5(&ffmpeg, &ref_path);
    let tf_hashes = ffmpeg_framemd5(&ffmpeg, &tf_name);
    let _ = std::fs::remove_file(&tf_name);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(tf_hashes, ref_hashes, "tempfile framemd5 mismatch");
}

/// `ffprobe -show_entries` on a port-written raw file reports the expected
/// stream geometry and pixel format.
#[test]
fn live_ffprobe_rawvideo_stream() {
    let Some(ffmpeg) = system_bin("ffmpeg", "ORACLE_FFMPEG") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = system_bin("ffprobe", "ORACLE_FFPROBE") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };
    let dir = scratch_dir("live_probe");
    let ref_path = dir.join("ref.yuv");
    let port_path = dir.join("port.yuv");
    ffmpeg_generate_raw(&ffmpeg, &ref_path);

    let mut src =
        rustmpeg_codecs_video::file_open::avpriv_fopen_utf8(ref_path.to_str().unwrap(), "rb")
            .expect("port read ref");
    let mut dst = rustmpeg_codecs_video::file_open::avpriv_open(
        port_path.to_str().unwrap(),
        rustmpeg_codecs_video::file_open::O_RDWR
            | rustmpeg_codecs_video::file_open::O_CREAT
            | rustmpeg_codecs_video::file_open::O_TRUNC,
        0o666,
    )
    .expect("port write port");
    std::io::copy(&mut src, &mut dst).unwrap();
    drop(src);
    drop(dst);

    let entries = ffprobe_stream_entries(&ffprobe, &port_path);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        entries,
        ["width=32", "height=32", "pix_fmt=yuv420p"],
        "ffprobe stream entries mismatch"
    );
}