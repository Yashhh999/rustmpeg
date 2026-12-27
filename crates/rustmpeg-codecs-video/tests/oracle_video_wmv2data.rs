//! Oracle tests for `rustmpeg_codecs_video::wmv2data` — the two
//! `const uint8_t[64]` coefficient scan tables of `FFmpeg` release/9.1
//! `libavcodec/wmv2data.c`.
//!
//! The C file contains no functions, only data, so the checks are:
//!
//! * data equality against hex fixtures dumped from the pinned release/9.1
//!   `wmv2data.c` compiled verbatim with gcc (it includes only
//!   `<stdint.h>`, so it builds standalone),
//! * an FNV-1a 64 checksum of the concatenated tables, as printed by that C
//!   dumper,
//! * structural properties (8x4 / 4x8 half-block scans, implicit C
//!   zero-fill of entries 32..=63, exact `[u8; 64]` const type),
//! * a runtime oracle: walk `PATH` for a real ffmpeg/ffprobe (skipping the
//!   workspace's own `target` CLI binaries and any build whose `-version`
//!   mentions "rustmpeg"), then locate every table byte for byte inside that
//!   binary.

use std::io::Read;
use std::path::Path;
use std::process::Command;

/// FNV-1a 64 of the concatenation of both tables in C declaration order
/// (`ff_wmv2_scantableA`, `ff_wmv2_scantableB`), printed by the
/// gcc-compiled C dumper.
const C_DUMP_FNV1A64: u64 = 0xdb08_75d5_bd1e_89b7;

const FF_WMV2_SCANTABLE_A_HEX: &str = concat!(
    "0001020803090a10040b1118120c0513190d141a1b06151c0e161d071e0f171f",
    "0000000000000000000000000000000000000000000000000000000000000000",
);
const FF_WMV2_SCANTABLE_B_HEX: &str = concat!(
    "0008011009181102200a19281230211a3829220331390b2a13321b3a232b333b",
    "0000000000000000000000000000000000000000000000000000000000000000",
);

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex string length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex digit"))
        .collect()
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn tables_match_c_source_hex() {
    let want = hex_bytes(FF_WMV2_SCANTABLE_A_HEX);
    assert_eq!(want.len(), 64);
    assert_eq!(
        &rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableA[..],
        &want[..]
    );

    let want = hex_bytes(FF_WMV2_SCANTABLE_B_HEX);
    assert_eq!(want.len(), 64);
    assert_eq!(
        &rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableB[..],
        &want[..]
    );
}

#[test]
fn fnv1a64_checksum_matches_c_dump() {
    let mut all = Vec::new();
    all.extend_from_slice(&rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableA);
    all.extend_from_slice(&rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableB);
    assert_eq!(all.len(), 64 + 64);
    assert_eq!(fnv1a64(&all), C_DUMP_FNV1A64);
}

#[test]
fn table_properties() {
    let a = &rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableA;
    let b = &rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableB;

    // C aggregate initialization: declared [64], only 32 explicit
    // initializers, the tail is zero-filled.
    assert_eq!(a.len(), 64);
    assert_eq!(b.len(), 64);
    assert!(a[32..].iter().all(|&v| v == 0), "table A tail");
    assert!(b[32..].iter().all(|&v| v == 0), "table B tail");

    // Table A: 8x4 scan of the top half of an 8x8 block -> a permutation of
    // 0..=31, DC coefficient (position 0) first.
    let mut seen = [false; 32];
    for &v in &a[..32] {
        assert!(v < 32, "table A value {v} out of range");
        let vi = usize::from(v);
        assert!(!seen[vi], "table A value {v} duplicated");
        seen[vi] = true;
    }
    assert!(
        seen.iter().all(|&s| s),
        "table A must be a permutation of 0..=31"
    );
    assert_eq!(a[0], 0, "table A DC first");

    // Table B: 4x8 scan of the left half of an 8x8 block -> exactly the set
    // {row * 8 + col : row < 8, col < 4}, each position once, DC coefficient
    // (position 0) first.
    let mut seen = [false; 64];
    for &v in &b[..32] {
        let v = usize::from(v);
        assert!(v < 64, "table B value {v} out of range");
        assert!(!seen[v], "table B value {v} duplicated");
        seen[v] = true;
        assert!(v % 8 < 4, "table B value {v} outside the 4x8 left half");
    }
    for row in 0..8 {
        for col in 0..4 {
            assert!(seen[row * 8 + col], "table B missing {row}x{col}");
        }
    }
    assert_eq!(b[0], 0, "table B DC first");
}

#[test]
fn tables_are_const_u8_64() {
    // The C symbols are `const uint8_t[64]`; consumers (the MS-MPEG4 block
    // decoder's `block[scan_table[i]]` scatter and the VC-1 `zz_8x4` /
    // `zz_4x8` pointers) require exactly `[u8; 64]`, const-evaluable.
    const A: [u8; 64] = rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableA;
    const B: [u8; 64] = rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableB;
    assert_eq!(A[0], 0);
    assert_eq!(A[31], 31);
    assert_eq!(B[0], 0);
    assert_eq!(B[31], 59);
}

/// Walk `PATH` for a real ffmpeg/ffprobe, skipping the workspace's own
/// `ffmpeg`/`ffprobe` CLI binaries (under any `target` directory) and any
/// build whose `-version` output mentions "rustmpeg". Returns the path and
/// the first line of `-version`, preferring a 9.1 build.
fn find_real_ffmpeg() -> Option<(std::path::PathBuf, String)> {
    let path = std::env::var_os("PATH")?;
    let mut candidates = Vec::new();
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
            if candidate.is_file() {
                candidates.push(candidate);
            }
        }
    }

    let mut best: Option<(std::path::PathBuf, String)> = None;
    for candidate in candidates {
        let Ok(out) = Command::new(&candidate).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let combined = format!("{stdout}{stderr}");
        let lowered = combined.to_lowercase();
        if lowered.contains("rustmpeg") || !lowered.contains("version") {
            continue;
        }
        let first = stdout.lines().next().unwrap_or("").to_string();
        if first.contains("version 9.1") {
            return Some((candidate, first));
        }
        if best.is_none() {
            best = Some((candidate, first));
        }
    }
    best
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let first = *needle.first()?;
    if needle.len() > hay.len() {
        return None;
    }
    let mut start = 0;
    while start + needle.len() <= hay.len() {
        let rel = hay[start..].iter().position(|&b| b == first)?;
        let at = start + rel;
        if at + needle.len() > hay.len() {
            return None;
        }
        if &hay[at..at + needle.len()] == needle {
            return Some(at);
        }
        start = at + 1;
    }
    None
}

fn binary_contains_all(path: &Path, needles: &[&[u8]]) -> std::io::Result<Vec<bool>> {
    let mut found = vec![false; needles.len()];
    let mut file = std::fs::File::open(path)?;
    let mut overlap: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; 1 << 20];
    let keep = needles.iter().map(|n| n.len()).max().unwrap_or(1) - 1;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut data = Vec::with_capacity(overlap.len() + n);
        data.extend_from_slice(&overlap);
        data.extend_from_slice(&buf[..n]);
        for (i, needle) in needles.iter().enumerate() {
            if !found[i] && find_sub(&data, needle).is_some() {
                found[i] = true;
            }
        }
        if found.iter().all(|&f| f) {
            return Ok(found);
        }
        overlap = if data.len() >= keep {
            data[data.len() - keep..].to_vec()
        } else {
            data
        };
    }
    Ok(found)
}

#[test]
fn real_ffmpeg_91_binary_contains_tables() {
    let Some((bin, version)) = find_real_ffmpeg() else {
        eprintln!("no real ffmpeg/ffprobe on PATH; skipping binary oracle");
        return;
    };
    eprintln!("binary oracle: {} ({})", bin.display(), version);

    let needles: [&[u8]; 2] = [
        &rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableA[..],
        &rustmpeg_codecs_video::wmv2data::ff_wmv2_scantableB[..],
    ];
    let names = ["ff_wmv2_scantableA", "ff_wmv2_scantableB"];

    let found = binary_contains_all(&bin, &needles).expect("read oracle binary");
    for (name, &ok) in names.iter().zip(&found) {
        assert!(ok, "{name} not found in {}", bin.display());
    }
}
