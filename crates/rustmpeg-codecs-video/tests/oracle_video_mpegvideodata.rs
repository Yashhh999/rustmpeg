//! Oracle tests for `rustmpeg_codecs_video::mpegvideodata` — the five
//! `const uint8_t` tables of `FFmpeg` release/9.1
//! `libavcodec/mpegvideodata.c`.
//!
//! The C file contains no functions, only data, so the checks are:
//!
//! * data equality against hex fixtures dumped from the pinned release/9.1
//!   `mpegvideodata.c` compiled verbatim with gcc (it includes only
//!   `<stdint.h>`, so it builds standalone),
//! * an FNV-1a 64 checksum of the concatenated tables, as printed by that C
//!   dumper,
//! * structural properties (identity / monotone / constant rows / scan
//!   permutations),
//! * entry-for-entry agreement with the pre-existing `UPPER_CASE` copies in
//!   `mpeg12_tables`, `mpeg12enc_tables` and `h263_tables`,
//! * a runtime oracle: walk `PATH` for a real ffmpeg/ffprobe (skipping the
//!   workspace's own `target` CLI binaries and any build whose `-version`
//!   mentions "rustmpeg"), then locate every table byte for byte inside that
//!   binary.

use std::io::Read;
use std::path::Path;
use std::process::Command;

/// FNV-1a 64 of the concatenation of all five tables in C declaration order
/// (`ff_default_chroma_qscale_table`, `ff_mpeg2_non_linear_qscale`,
/// `ff_mpeg12_dc_scale_table[0..4]`, `ff_alternate_horizontal_scan`,
/// `ff_alternate_vertical_scan`), printed by the gcc-compiled C dumper.
const C_DUMP_FNV1A64: u64 = 0xaaf0_8c96_788a_fe83;

const FF_DEFAULT_CHROMA_QSCALE_TABLE_HEX: &str =
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const FF_MPEG2_NON_LINEAR_QSCALE_HEX: &str =
    "0001020304050607080a0c0e10121416181c2024282c30343840485058606870";
const FF_MPEG12_DC_SCALE_TABLE_HEX: &str = concat!(
    "0808080808080808080808080808080808080808080808080808080808080808",
    "0404040404040404040404040404040404040404040404040404040404040404",
    "0202020202020202020202020202020202020202020202020202020202020202",
    "0101010101010101010101010101010101010101010101010101010101010101",
);
const FF_ALTERNATE_HORIZONTAL_SCAN_HEX: &str = "00010203080910110a0b040506070f0e0d0c1312181920211a1b141516171c1d1e1f2223282930312a2b242526272c2d2e2f323338393a3b343536373c3d3e3f";
const FF_ALTERNATE_VERTICAL_SCAN_HEX: &str = "000810180109020a111920283038393129211a12030b040c131b222a323a232b333b141c050d060e151d242c343c252d353d161e070f171f262e363e272f373f";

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
    let want = hex_bytes(FF_DEFAULT_CHROMA_QSCALE_TABLE_HEX);
    assert_eq!(want.len(), 32);
    assert_eq!(
        &rustmpeg_codecs_video::mpegvideodata::ff_default_chroma_qscale_table[..],
        &want[..]
    );

    let want = hex_bytes(FF_MPEG2_NON_LINEAR_QSCALE_HEX);
    assert_eq!(want.len(), 32);
    assert_eq!(
        &rustmpeg_codecs_video::mpegvideodata::ff_mpeg2_non_linear_qscale[..],
        &want[..]
    );

    let want = hex_bytes(FF_MPEG12_DC_SCALE_TABLE_HEX);
    assert_eq!(want.len(), 128);
    let table = &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table;
    for (row, chunk) in table.iter().zip(want.chunks(32)) {
        assert_eq!(&row[..], chunk);
    }

    let want = hex_bytes(FF_ALTERNATE_HORIZONTAL_SCAN_HEX);
    assert_eq!(want.len(), 64);
    assert_eq!(
        &rustmpeg_codecs_video::mpegvideodata::ff_alternate_horizontal_scan[..],
        &want[..]
    );

    let want = hex_bytes(FF_ALTERNATE_VERTICAL_SCAN_HEX);
    assert_eq!(want.len(), 64);
    assert_eq!(
        &rustmpeg_codecs_video::mpegvideodata::ff_alternate_vertical_scan[..],
        &want[..]
    );
}

#[test]
fn fnv1a64_checksum_matches_c_dump() {
    let mut all = Vec::new();
    all.extend_from_slice(&rustmpeg_codecs_video::mpegvideodata::ff_default_chroma_qscale_table);
    all.extend_from_slice(&rustmpeg_codecs_video::mpegvideodata::ff_mpeg2_non_linear_qscale);
    let dc = &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table;
    for row in dc {
        all.extend_from_slice(row);
    }
    all.extend_from_slice(&rustmpeg_codecs_video::mpegvideodata::ff_alternate_horizontal_scan);
    all.extend_from_slice(&rustmpeg_codecs_video::mpegvideodata::ff_alternate_vertical_scan);
    assert_eq!(all.len(), 32 + 32 + 128 + 64 + 64);
    assert_eq!(fnv1a64(&all), C_DUMP_FNV1A64);
}

#[test]
fn table_properties() {
    let default_chroma = &rustmpeg_codecs_video::mpegvideodata::ff_default_chroma_qscale_table;
    for (i, &v) in default_chroma.iter().enumerate() {
        assert_eq!(v, u8::try_from(i).unwrap(), "default chroma qscale[{i}]");
    }

    let qscale = &rustmpeg_codecs_video::mpegvideodata::ff_mpeg2_non_linear_qscale;
    for (i, &v) in qscale.iter().enumerate().take(8) {
        assert_eq!(v, u8::try_from(i).unwrap(), "non-linear qscale[{i}]");
    }
    assert_eq!(qscale[31], 112);
    for w in qscale.windows(2) {
        assert!(w[1] > w[0], "non-linear qscale monotone");
    }

    let dc = &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table;
    for (k, row) in dc.iter().enumerate() {
        let want = 8u8 >> k;
        for (i, &v) in row.iter().enumerate() {
            assert_eq!(v, want, "dc scale[{k}][{i}]");
        }
    }

    let horizontal = &rustmpeg_codecs_video::mpegvideodata::ff_alternate_horizontal_scan;
    let vertical = &rustmpeg_codecs_video::mpegvideodata::ff_alternate_vertical_scan;
    for (name, scan) in [
        ("horizontal", horizontal.as_slice()),
        ("vertical", vertical.as_slice()),
    ] {
        let mut seen = [false; 64];
        for &v in scan {
            assert!((v as usize) < 64, "{name} scan value {v} out of range");
            seen[v as usize] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "{name} scan is a permutation of 0..=63"
        );
    }

    assert_eq!(&horizontal[..4], &[0u8, 1, 2, 3][..]);
    assert_eq!(&horizontal[4..8], &[8u8, 9, 16, 17][..]);
    assert_eq!(&vertical[..4], &[0u8, 8, 16, 24][..]);
    assert_eq!(&vertical[4..8], &[1u8, 9, 2, 10][..]);
}

#[test]
fn cross_module_consistency_with_existing_copies() {
    // Earlier ports of mpeg12enc.c / h263.c already carry UPPER_CASE copies of
    // these tables; they must agree entry for entry with the canonical
    // mpegvideodata.c port.
    assert_eq!(
        rustmpeg_codecs_video::mpeg12_tables::ALTERNATE_VERTICAL_SCAN,
        rustmpeg_codecs_video::mpegvideodata::ff_alternate_vertical_scan
    );
    assert_eq!(
        rustmpeg_codecs_video::mpeg12enc_tables::ALTERNATE_HORIZONTAL_SCAN,
        rustmpeg_codecs_video::mpegvideodata::ff_alternate_horizontal_scan
    );
    assert_eq!(
        rustmpeg_codecs_video::mpeg12enc_tables::MPEG2_NON_LINEAR_QSCALE,
        rustmpeg_codecs_video::mpegvideodata::ff_mpeg2_non_linear_qscale
    );
    assert_eq!(
        rustmpeg_codecs_video::mpeg12enc_tables::MPEG12_DC_SCALE_TABLE,
        rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table
    );
    assert_eq!(
        rustmpeg_codecs_video::h263_tables::DEFAULT_CHROMA_QSCALE_TABLE,
        rustmpeg_codecs_video::mpegvideodata::ff_default_chroma_qscale_table
    );
    assert_eq!(
        rustmpeg_codecs_video::h263_tables::ALTERNATE_HORIZONTAL_SCAN,
        rustmpeg_codecs_video::mpegvideodata::ff_alternate_horizontal_scan
    );
    assert_eq!(
        rustmpeg_codecs_video::h263_tables::ALTERNATE_VERTICAL_SCAN,
        rustmpeg_codecs_video::mpegvideodata::ff_alternate_vertical_scan
    );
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

    let needles: [&[u8]; 8] = [
        &rustmpeg_codecs_video::mpegvideodata::ff_default_chroma_qscale_table[..],
        &rustmpeg_codecs_video::mpegvideodata::ff_mpeg2_non_linear_qscale[..],
        &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table[0][..],
        &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table[1][..],
        &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table[2][..],
        &rustmpeg_codecs_video::mpegvideodata::ff_mpeg12_dc_scale_table[3][..],
        &rustmpeg_codecs_video::mpegvideodata::ff_alternate_horizontal_scan[..],
        &rustmpeg_codecs_video::mpegvideodata::ff_alternate_vertical_scan[..],
    ];
    let names = [
        "ff_default_chroma_qscale_table",
        "ff_mpeg2_non_linear_qscale",
        "ff_mpeg12_dc_scale_table[0]",
        "ff_mpeg12_dc_scale_table[1]",
        "ff_mpeg12_dc_scale_table[2]",
        "ff_mpeg12_dc_scale_table[3]",
        "ff_alternate_horizontal_scan",
        "ff_alternate_vertical_scan",
    ];

    let found = binary_contains_all(&bin, &needles).expect("read oracle binary");
    for (name, &ok) in names.iter().zip(&found) {
        assert!(ok, "{name} not found in {}", bin.display());
    }
}
