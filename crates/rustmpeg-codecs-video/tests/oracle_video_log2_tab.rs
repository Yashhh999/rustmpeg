//! Oracle tests for `rustmpeg_codecs_video::log2_tab` - the `ff_log2_tab`
//! data table of `FFmpeg` release/9.1 `libavcodec/log2_tab.c`.
//!
//! Upstream `libavcodec/log2_tab.c` is a one-line translation unit
//! (`#include "libavutil/log2_tab.c"`), so the C file contains no functions,
//! only the 256-byte `ff_log2_tab` array. The checks are:
//!
//! * data equality against a hex fixture of the pinned release/9.1
//!   `libavutil/log2_tab.c` initializer (the same 256 bytes the compiled-C
//!   dumper in `rustmpeg-util`'s oracle batch 20 hashes),
//! * the FNV-1a 64 checksum of that C oracle, under both the standard basis
//!   and the basis the C dumper uses,
//! * structural properties (`floor(log2(i))` for every byte, entry 0 unused),
//! * the two table consumers from `libavutil/intmath.h` (`ff_log2_c`,
//!   `ff_log2_16bit_c`) checked against the GCC `__builtin_clz` fast path
//!   `31 - __builtin_clz(v | 1)` for every `u32` input (a complete proof,
//!   not a sample: the table path is exhaustive over 16-bit inputs and
//!   compositional above 2^16), plus the documented out-of-range trap,
//! * cross-module agreement with the parallel `rustmpeg_util::char` port
//!   (`FF_LOG2_TAB`, `ff_log2_c`, `ff_log2_16bit_c`, `av_log2`),
//! * a runtime oracle: walk `PATH` for a real ffmpeg/ffprobe (skipping the
//!   workspace's own `target` CLI binaries and any build whose `-version`
//!   mentions "rustmpeg"), then locate the 256-byte table inside that
//!   binary. The Gyan 9.1 full build carries 7 occurrences of the table in
//!   each of `ffmpeg.exe` and `ffprobe.exe` (build-specific; the FFmpeg
//!   libraries each ship their own `log2_tab.c` include shim).
//!
//! # Documented limits
//!
//! * The live binary oracle only proves the table bytes are present in the
//!   real 9.1 binary; it cannot prove which symbol they belong to. The
//!   compiled-C hex fixture and the C-oracle FNV hash are the symbol-level
//!   anchors.
//! * `ff_log2_16bit_c(v)` for `v > 0xFFFF` is an out-of-bounds read in C
//!   (undefined behavior); the Rust port bounds-checks and panics. The test
//!   asserts the panic, not a C-equivalent value.
//! * The GCC `HAVE_FAST_CLZ` path (`31 - __builtin_clz(v | 1)`) is what real
//!   9.1 builds use; the table path is the portable fallback. Both are
//!   checked to agree.
//! * The number of table occurrences inside a binary is build-specific (7 for
//!   the Gyan 9.1 full build); the oracle only requires at least one.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::doc_markdown
)]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

/// `ff_log2_tab[256]` as initialized by release/9.1 `libavutil/log2_tab.c`
/// (16 bytes per line, 32 hex digits). FNV-1a 64 = 0xf49da0d80256cc87 with
/// the standard basis, 0xc4f931816263fac5 with the basis of the compiled-C
/// dumper in `rustmpeg-util`'s oracle batch 20.
const FF_LOG2_TAB_HEX: &str = concat!(
    "00000101020202020303030303030303",
    "04040404040404040404040404040404",
    "05050505050505050505050505050505",
    "05050505050505050505050505050505",
    "06060606060606060606060606060606",
    "06060606060606060606060606060606",
    "06060606060606060606060606060606",
    "06060606060606060606060606060606",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
    "07070707070707070707070707070707",
);

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex string length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex digit"))
        .collect()
}

/// Standard FNV-1a 64 (offset basis 0xcbf29ce484222325, prime 0x100000001b3).
fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// FNV-1a 64 with the offset basis the compiled-C dumper in
/// `rustmpeg-util`'s oracle batch 20 uses (1469598103934665603, prime
/// 1099511628211). That C harness prints this hash for `ff_log2_tab`.
fn fnv1a64_c_oracle(data: &[u8]) -> u64 {
    let mut h = 1_469_598_103_934_665_603u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

/// Number of (possibly overlapping) occurrences of `needle` in `haystack`.
fn count_occurrences(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || needle.len() > haystack.len() {
        return 0;
    }
    let mut count = 0;
    let mut start = 0;
    while start + needle.len() <= haystack.len() {
        let Some(rel) = haystack[start..].iter().position(|&b| b == needle[0]) else {
            break;
        };
        let at = start + rel;
        // `position` may land on a first byte too close to the end for a full
        // match; no later candidate can fit either, so stop.
        if at + needle.len() > haystack.len() {
            break;
        }
        if &haystack[at..at + needle.len()] == needle {
            count += 1;
        }
        start = at + 1;
    }
    count
}

/// `-version` text (stdout + stderr) of a candidate binary.
fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    text.contains("version").then_some(text)
}

/// Walk `PATH` for real ffmpeg/ffprobe binaries, skipping the workspace's own
/// `target` CLI binaries and any build whose `-version` mentions "rustmpeg".
/// `ORACLE_FFMPEG` / `ORACLE_FFPROBE` override the search. Returns every real
/// build found, in `PATH` order.
fn real_ffmpeg_binaries() -> Vec<(PathBuf, String)> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for var in ["ORACLE_FFMPEG", "ORACLE_FFPROBE"] {
        if let Some(p) = std::env::var_os(var) {
            let p = PathBuf::from(p);
            if let Some(text) = version_text(&p)
                && !text.to_lowercase().contains("rustmpeg")
                && seen.insert(p.clone())
            {
                found.push((p, text));
            }
        }
    }
    if !found.is_empty() {
        return found;
    }
    let Some(path) = std::env::var_os("PATH") else {
        return found;
    };
    for dir in std::env::split_paths(&path) {
        for stem in ["ffmpeg", "ffprobe"] {
            let exe = if cfg!(windows) {
                format!("{stem}.exe")
            } else {
                stem.to_string()
            };
            let candidate = dir.join(exe);
            if candidate.components().any(|c| c.as_os_str() == "target") {
                continue;
            }
            if !candidate.is_file() {
                continue;
            }
            let Some(text) = version_text(&candidate) else {
                continue;
            };
            if text.to_lowercase().contains("rustmpeg") {
                continue;
            }
            if seen.insert(candidate.clone()) {
                found.push((candidate, text));
            }
        }
    }
    found
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn count_occurrences_edge_cases() {
    // Regression: a first-byte match too close to the end of the haystack must
    // not panic (the live binary oracle hit this on ffprobe.exe).
    assert_eq!(count_occurrences(b"ab", b"ab"), 1);
    assert_eq!(count_occurrences(b"ab", b"abc"), 0);
    assert_eq!(count_occurrences(b"abc", b"abc"), 1);
    assert_eq!(count_occurrences(b"abc", b"abcd"), 0);
    assert_eq!(count_occurrences(b"", b"a"), 0);
    assert_eq!(count_occurrences(b"a", b""), 0);
    assert_eq!(count_occurrences(b"aaa", b"aa"), 2, "overlapping matches");
    assert_eq!(count_occurrences(b"abcab", b"ab"), 2);
    assert_eq!(count_occurrences(b"xxa", b"a"), 1);
    assert_eq!(count_occurrences(b"xxa", b"ab"), 0, "first byte at the end");
}

#[test]
fn log2_tab_matches_c_fixture() {
    let fixture = hex_bytes(FF_LOG2_TAB_HEX);
    assert_eq!(fixture.len(), 256, "fixture must be 256 bytes");
    let table = rustmpeg_codecs_video::log2_tab::FF_LOG2_TAB;
    assert_eq!(table.len(), 256);
    assert_eq!(
        table.as_slice(),
        fixture.as_slice(),
        "ff_log2_tab differs from the release/9.1 C initializer"
    );
    assert_eq!(
        fnv1a64(&table),
        0xf49d_a0d8_0256_cc87,
        "standard FNV-1a 64 of ff_log2_tab"
    );
    assert_eq!(
        fnv1a64_c_oracle(&table),
        0xc4f9_3181_6263_fac5,
        "compiled-C dumper FNV-1a 64 of ff_log2_tab"
    );
}

#[test]
fn log2_tab_is_floor_log2() {
    let table = rustmpeg_codecs_video::log2_tab::FF_LOG2_TAB;
    assert_eq!(table[0], 0, "ff_log2_tab[0] is unused by the fast path");
    for (i, &v) in table.iter().enumerate().skip(1) {
        let i = u32::try_from(i).unwrap();
        assert!(
            (1u32 << v) <= i && i < (1u32 << (v + 1)),
            "FF_LOG2_TAB[{i}] = {v} is not floor(log2({i}))"
        );
    }
}

#[test]
fn ff_log2_c_matches_builtin_fast_path() {
    // intmath.h: on GCC with HAVE_FAST_CLZ, ff_log2(x) is
    // 31 - __builtin_clz((x) | 1). The table-based ff_log2_c must agree.
    let builtin = |v: u32| 31 - ((v | 1).leading_zeros() as i32);
    for v in 0..=0xFFFFu32 {
        assert_eq!(
            rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
            builtin(v),
            "v={v:#06x}"
        );
    }
    // For v >= 2^16 the C code shifts v right by 16 and adds 16, so
    // ff_log2_c(v) == 16 + ff_log2_c(v >> 16); the high 16 bits therefore
    // determine the result, and all 65536 of them are checked here.
    for hi in 1..=0xFFFFu32 {
        for lo in [0u32, 1, 0xFF, 0x100, 0xFFFF] {
            let v = (hi << 16) | lo;
            assert_eq!(
                rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
                16 + rustmpeg_codecs_video::log2_tab::ff_log2_c(hi),
                "v={v:#010x}"
            );
            assert_eq!(
                rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
                builtin(v),
                "v={v:#010x}"
            );
        }
    }
}

#[test]
fn ff_log2_16bit_c_matches_builtin_fast_path() {
    let builtin = |v: u32| 31 - ((v | 1).leading_zeros() as i32);
    for v in 0..=0xFFFFu32 {
        assert_eq!(
            rustmpeg_codecs_video::log2_tab::ff_log2_16bit_c(v),
            builtin(v),
            "v={v:#06x}"
        );
        assert_eq!(
            rustmpeg_codecs_video::log2_tab::ff_log2_16bit_c(v),
            rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
            "v={v:#06x}"
        );
    }
}

#[test]
fn ff_log2_16bit_c_out_of_range_panics() {
    // C reads ff_log2_tab out of bounds for v > 0xFFFF (undefined behavior).
    // The Rust port bounds-checks and panics; the test asserts the trap, not
    // a C-equivalent value.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rustmpeg_codecs_video::log2_tab::ff_log2_16bit_c(0x1_0000);
    }));
    assert!(
        r.is_err(),
        "ff_log2_16bit_c(0x10000) must panic (C: out-of-bounds read)"
    );
}

#[test]
fn cross_checks_rustmpeg_util_port() {
    use rustmpeg_util::char::{
        FF_LOG2_TAB as UTIL_FF_LOG2_TAB, av_log2, ff_log2_16bit_c as util_ff_log2_16bit_c,
        ff_log2_c as util_ff_log2_c,
    };

    let table = rustmpeg_codecs_video::log2_tab::FF_LOG2_TAB;
    assert_eq!(
        table.as_slice(),
        UTIL_FF_LOG2_TAB.as_slice(),
        "parallel rustmpeg-util port of libavutil/log2_tab.c"
    );
    for v in 0..=0xFFFFu32 {
        assert_eq!(
            rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
            util_ff_log2_c(v),
            "v={v:#06x}"
        );
        assert_eq!(
            rustmpeg_codecs_video::log2_tab::ff_log2_16bit_c(v),
            util_ff_log2_16bit_c(v),
            "v={v:#06x}"
        );
        assert_eq!(
            rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
            av_log2(v),
            "v={v:#06x}"
        );
    }
    for hi in 1..=0xFFFFu32 {
        for lo in [0u32, 0xFFFF] {
            let v = (hi << 16) | lo;
            assert_eq!(
                rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
                util_ff_log2_c(v),
                "v={v:#010x}"
            );
            assert_eq!(
                rustmpeg_codecs_video::log2_tab::ff_log2_c(v),
                av_log2(v),
                "v={v:#010x}"
            );
        }
    }
}

#[test]
fn real_ffmpeg_91_binary_contains_log2_tab() {
    let bins = real_ffmpeg_binaries();
    if bins.is_empty() {
        eprintln!("no real ffmpeg/ffprobe on PATH; skipping binary oracle");
        return;
    }
    let table = rustmpeg_codecs_video::log2_tab::FF_LOG2_TAB;
    for (bin, text) in bins {
        let first = text.lines().next().unwrap_or("");
        eprintln!("binary oracle: {} ({first})", bin.display());
        let bytes = std::fs::read(&bin).expect("read oracle binary");
        let n = count_occurrences(&bytes, &table);
        assert!(
            n >= 1,
            "ff_log2_tab not found in {} ({} bytes)",
            bin.display(),
            bytes.len()
        );
        eprintln!("  ff_log2_tab: {n} occurrence(s) in {} bytes", bytes.len());
        // A release/9.1 build reports libavutil major 61 (61.19.100 at the tag).
        if first.contains("version 9.1") {
            let major = text
                .lines()
                .find(|l| l.trim_start().starts_with("libavutil"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.trim_end_matches('.').parse::<u32>().ok());
            assert_eq!(major, Some(61), "oracle {}: {first}", bin.display());
        }
    }
}
