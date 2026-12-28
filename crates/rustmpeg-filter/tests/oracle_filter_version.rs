//! Oracle tests for `rustmpeg_filter::version` — the port of
//! `libavfilter/version.c` + `version.h` + `version_major.h`
//! (FFmpeg release/9.1, git `08fe207`).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/oracle_filter_version.txt` is the byte-identical
//! transcript of two independent gcc-compiled C harnesses
//! (`gcc -O2 -fwrapv -Wall -Wextra`):
//!
//! 1. `tests/oracle_filter_version/harness_link.c` links the **real static
//!    FFmpeg 9.1 build** (`/home/vscode/ffmpeg9-inst`, git `08fe207`,
//!    configured `--disable-asm --enable-static --disable-shared`) and calls
//!    `avfilter_version()` / `avfilter_configuration()` /
//!    `avfilter_license()` / `av_filter_ffversion` from the compiled
//!    `libavfilter.a` — the exact code the live `/usr/local/bin/ffmpeg`
//!    binary was built from.
//! 2. `tests/oracle_filter_version/harness_verbatim.c` `#include`s the
//!    **verbatim** upstream `version.c` (byte-identical copy kept in
//!    `tests/oracle_filter_version/version_verbatim.c`, sha256
//!    `5cb6948856b7d01d3c31002b93c0d595ad42d52e56aba0dbc43cbdc261877a06`,
//!    identical to the GitHub release/9.1 fetch and to the configured
//!    `/home/vscode/ffmpeg9` tree) together with the real generated headers
//!    (`config.h`, `libavutil/ffversion.h`, `libavfilter/version.h` +
//!    `version_major.h`).
//!
//! Both transcripts were verified identical with `diff`, so the fixture is
//! validated against the actual 9.1 build, not just against stubs.
//!
//! # Regenerating
//!
//! ```text
//! cd crates/rustmpeg-filter/tests/oracle_filter_version
//! gcc -O2 -fwrapv -Wall -Wextra -I/home/vscode/ffmpeg9-inst/include \
//!     -o harness_link harness_link.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavfilter -lavutil -lm -lz -latomic -pthread
//! ./harness_link > ../fixtures/oracle_filter_version.txt
//!
//! gcc -O2 -fwrapv -Wall -Wextra -I/home/vscode/ffmpeg9 \
//!     -I/home/vscode/ffmpeg9/libavfilter -I/home/vscode/ffmpeg9/libavutil \
//!     -o harness_verbatim harness_verbatim.c -lm
//! ./harness_verbatim | diff - ../fixtures/oracle_filter_version.txt
//! ```
//!
//! # Coverage
//!
//! * `version_matches_c_oracle`: the Rust driver reproduces the fixture
//!   line-for-line — the four symbols, their byte lengths, raw hex dumps,
//!   the `LICENSE_PREFIX` pointer-arithmetic probe and the
//!   major/minor/micro extraction.
//! * `version_constants_match_release_9_1`: the full macro surface
//!   (`LIBAVFILTER_VERSION_*`, `LIBAVFILTER_BUILD`, `LIBAVFILTER_IDENT`,
//!   `AV_FILTER_FFVERSION`, `FFMPEG_VERSION`/`FFMPEG_CONFIGURATION`/
//!   `FFMPEG_LICENSE`).
//! * `license_prefix_trick`: pins that `avfilter_license()` returns the bare
//!   `FFMPEG_LICENSE` body — the byte range starting at
//!   `sizeof("libavfilter license: ") - 1` of the concatenated literal —
//!   and never the prefixed string.
//! * `fixture_hex_decodes_to_strings`: independently parses the fixture
//!   (no driver reuse) and checks every field, including that the hex
//!   dumps decode to the same strings.
//! * `version_matches_ffmpeg_cli`: live cross-check against
//!   `/usr/local/bin/ffmpeg -hide_banner -version` — the banner token, the
//!   `libavfilter` triple and the `configuration:` line must all match this
//!   port.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::process::Command;

use rustmpeg_filter::version::{
    AV_FILTER_FFVERSION, FFMPEG_CONFIGURATION, FFMPEG_LICENSE, FFMPEG_VERSION, LIBAVFILTER_BUILD,
    LIBAVFILTER_IDENT, LIBAVFILTER_VERSION, LIBAVFILTER_VERSION_INT, LIBAVFILTER_VERSION_MAJOR,
    LIBAVFILTER_VERSION_MICRO, LIBAVFILTER_VERSION_MINOR, avfilter_configuration, avfilter_license,
    avfilter_version,
};

const ORACLE: &str = include_str!("fixtures/oracle_filter_version.txt");

/// Locate the system FFmpeg executable, skipping any local `rustmpeg` CLI
/// that Cargo puts in `target/debug` and prepends to `PATH` while running
/// tests.
fn system_ffmpeg() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let exe = dir.join(if cfg!(windows) {
            "ffmpeg.exe"
        } else {
            "ffmpeg"
        });
        if !exe.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&exe)
            .args(["-hide_banner", "-version"])
            .output()
        else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("rustmpeg") {
            continue;
        }
        return Some(exe);
    }
    None
}

fn hex_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

/// Reproduces the C harness transcript (`harness_link.c` /
/// `harness_verbatim.c`) from the Rust port.
fn driver_output() -> String {
    let ffv = AV_FILTER_FFVERSION;
    let conf = avfilter_configuration();
    let lic = avfilter_license();
    let ver = avfilter_version();
    let mut out = String::new();
    let _ = writeln!(out, "LIBAVFILTER_VERSION_ORACLE 9.1");
    let _ = writeln!(out, "av_filter_ffversion={ffv}");
    let _ = writeln!(out, "avfilter_version={ver}");
    let _ = writeln!(out, "avfilter_configuration={conf}");
    let _ = writeln!(out, "avfilter_license={lic}");
    let _ = writeln!(out, "ffversion_len={}", ffv.len());
    let _ = writeln!(out, "configuration_len={}", conf.len());
    let _ = writeln!(out, "license_len={}", lic.len());
    let _ = writeln!(out, "ffversion_hex={}", hex_encode(ffv));
    let _ = writeln!(out, "configuration_hex={}", hex_encode(conf));
    let _ = writeln!(out, "license_hex={}", hex_encode(lic));
    let _ = writeln!(
        out,
        "license_has_prefix={}",
        usize::from(lic.starts_with("libavfilter license: "))
    );
    let _ = writeln!(out, "version_major={}", ver >> 16);
    let _ = writeln!(out, "version_minor={}", (ver >> 8) & 0xff);
    let _ = writeln!(out, "version_micro={}", ver & 0xff);
    out
}

// ===========================================================================
// libavfilter/version.c
// ===========================================================================

#[test]
fn version_matches_c_oracle() {
    let got = driver_output();
    assert_eq!(
        got.strip_suffix('\n').unwrap_or(&got),
        ORACLE.strip_suffix('\n').unwrap_or(ORACLE),
        "Rust driver diverged from the gcc-compiled C harness transcript"
    );
}

#[test]
fn version_constants_match_release_9_1() {
    assert_eq!(LIBAVFILTER_VERSION_MAJOR, 12);
    assert_eq!(LIBAVFILTER_VERSION_MINOR, 8);
    assert_eq!(LIBAVFILTER_VERSION_MICRO, 100);
    assert_eq!(LIBAVFILTER_VERSION_INT, (12 << 16) | (8 << 8) | 100);
    assert_eq!(LIBAVFILTER_VERSION_INT, 788_580);
    assert_eq!(LIBAVFILTER_VERSION, "12.8.100");
    assert_eq!(LIBAVFILTER_BUILD, LIBAVFILTER_VERSION_INT);
    assert_eq!(LIBAVFILTER_IDENT, "Lavfi12.8.100");
    assert_eq!(avfilter_version(), 788_580);
    assert_eq!(avfilter_version(), LIBAVFILTER_VERSION_INT as u32);
    assert_eq!(avfilter_configuration(), FFMPEG_CONFIGURATION);
    assert_eq!(avfilter_license(), FFMPEG_LICENSE);
    assert_eq!(FFMPEG_VERSION, "08fe207");
    assert_eq!(FFMPEG_LICENSE, "LGPL version 2.1 or later");
    assert_eq!(
        FFMPEG_CONFIGURATION,
        "--disable-asm --disable-doc --enable-static --disable-shared --prefix=/home/vscode/ffmpeg9-inst --disable-debug"
    );
    assert_eq!(AV_FILTER_FFVERSION, "FFmpeg version 08fe207");
    assert_eq!(
        AV_FILTER_FFVERSION,
        format!("FFmpeg version {FFMPEG_VERSION}").as_str()
    );
}

#[test]
fn license_prefix_trick() {
    // C:
    //   #define LICENSE_PREFIX "libavfilter license: "
    //   return &LICENSE_PREFIX FFMPEG_LICENSE[sizeof(LICENSE_PREFIX) - 1];
    // Adjacent-literal concatenation, then index `sizeof(LICENSE_PREFIX)-1`
    // (== 21) skips the whole prefix: the result is FFMPEG_LICENSE itself.
    const LICENSE_PREFIX: &str = "libavfilter license: ";
    assert_eq!(LICENSE_PREFIX.len(), 21);
    let concatenated = format!("{LICENSE_PREFIX}{FFMPEG_LICENSE}");
    assert_eq!(
        concatenated,
        "libavfilter license: LGPL version 2.1 or later"
    );
    assert_eq!(&concatenated[LICENSE_PREFIX.len()..], avfilter_license());
    assert_eq!(avfilter_license(), FFMPEG_LICENSE);
    assert_eq!(avfilter_license(), "LGPL version 2.1 or later");
    assert!(!avfilter_license().starts_with("libavfilter"));
    assert_eq!(avfilter_license().len(), 25);
}

#[test]
fn fixture_hex_decodes_to_strings() {
    // Independent parse of the committed fixture (no driver reuse).
    let mut fields: BTreeMap<String, String> = BTreeMap::new();
    let mut header: Option<String> = None;
    for line in ORACLE.lines() {
        if let Some(rest) = line.strip_prefix("LIBAVFILTER_VERSION_ORACLE ") {
            header = Some(rest.to_string());
            continue;
        }
        let (k, v) = line.split_once('=').unwrap_or((line, ""));
        fields.insert(k.to_string(), v.to_string());
    }
    assert_eq!(header.as_deref(), Some("9.1"));

    assert_eq!(
        fields.get("av_filter_ffversion").map(String::as_str),
        Some(AV_FILTER_FFVERSION)
    );
    assert_eq!(
        fields.get("avfilter_version").map(String::as_str),
        Some("788580")
    );
    assert_eq!(
        fields.get("avfilter_configuration").map(String::as_str),
        Some(avfilter_configuration())
    );
    assert_eq!(
        fields.get("avfilter_license").map(String::as_str),
        Some(avfilter_license())
    );
    assert_eq!(fields.get("ffversion_len").map(String::as_str), Some("22"));
    assert_eq!(
        fields.get("configuration_len").map(String::as_str),
        Some("111")
    );
    assert_eq!(fields.get("license_len").map(String::as_str), Some("25"));
    assert_eq!(
        hex_decode(
            fields
                .get("ffversion_hex")
                .map(String::as_str)
                .unwrap_or("")
        ),
        AV_FILTER_FFVERSION.as_bytes()
    );
    assert_eq!(
        hex_decode(
            fields
                .get("configuration_hex")
                .map(String::as_str)
                .unwrap_or("")
        ),
        avfilter_configuration().as_bytes()
    );
    assert_eq!(
        hex_decode(fields.get("license_hex").map(String::as_str).unwrap_or("")),
        avfilter_license().as_bytes()
    );
    assert_eq!(
        fields.get("license_has_prefix").map(String::as_str),
        Some("0")
    );
    assert_eq!(fields.get("version_major").map(String::as_str), Some("12"));
    assert_eq!(fields.get("version_minor").map(String::as_str), Some("8"));
    assert_eq!(fields.get("version_micro").map(String::as_str), Some("100"));
}

#[test]
fn version_matches_ffmpeg_cli() {
    let Some(ffmpeg) = system_ffmpeg() else {
        return; // ffmpeg not on PATH: documented skip
    };
    let Ok(out) = Command::new(&ffmpeg)
        .args(["-hide_banner", "-version"])
        .output()
    else {
        return; // ffmpeg not runnable: documented skip
    };
    if !out.status.success() {
        return;
    }
    let text = String::from_utf8_lossy(&out.stdout);

    // Banner: "ffmpeg version <token> Copyright ..." — the token must be the
    // pinned oracle build's FFMPEG_VERSION.
    let first = text.lines().next().unwrap_or("");
    assert!(
        first.starts_with("ffmpeg version "),
        "unexpected first line: {first}"
    );
    let token = first["ffmpeg version ".len()..]
        .split_whitespace()
        .next()
        .unwrap_or("");
    assert_eq!(
        token, FFMPEG_VERSION,
        "oracle banner version {token} vs FFMPEG_VERSION {FFMPEG_VERSION}"
    );

    // "libavfilter    12.  8.100 / 12.  8.100"
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("libavfilter "))
        .expect("libavfilter line in ffmpeg -version");
    let first_part = line
        .split("libavfilter")
        .nth(1)
        .unwrap_or("")
        .split('/')
        .next()
        .unwrap_or("");
    let parts: Vec<u32> = first_part
        .split('.')
        .map(|s| s.trim().parse::<u32>().unwrap())
        .collect();
    assert_eq!(
        parts,
        vec![
            LIBAVFILTER_VERSION_MAJOR,
            LIBAVFILTER_VERSION_MINOR,
            LIBAVFILTER_VERSION_MICRO
        ]
    );
    assert_eq!(
        avfilter_version(),
        (LIBAVFILTER_VERSION_MAJOR << 16)
            | (LIBAVFILTER_VERSION_MINOR << 8)
            | LIBAVFILTER_VERSION_MICRO
    );

    // "configuration: <FFMPEG_CONFIGURATION>"
    let conf_line = text
        .lines()
        .find(|l| l.starts_with("configuration: "))
        .expect("configuration line in ffmpeg -version");
    assert_eq!(
        &conf_line["configuration: ".len()..],
        FFMPEG_CONFIGURATION,
        "live ffmpeg configuration line diverged from the port"
    );
    assert_eq!(avfilter_configuration(), FFMPEG_CONFIGURATION);
}
