//! Oracle tests for `rustmpeg_codecs_video::hq_common` - the constant data
//! of `FFmpeg` release/9.1 `libavcodec/hq_common.c` + `hq_common.h`.
//!
//! The C file contains no functions, only the static decode table
//! `ff_hq_cbp_vlc` (32 `VLCElem` entries, root width `HQ_CBP_VLC_BITS = 5`)
//! used by the Canopus HQ/HQA decoder to read the coded block pattern, so
//! the checks are:
//!
//! * data equality against a hex fixture dumped by gcc 15.2.0 from the
//!   pinned release/9.1 `hq_common.c` compiled verbatim (only `vlc.h` and
//!   `libavutil/attributes_internal.h` stubbed, reproducing the exact
//!   `VLCElem` layout), little-endian native layout,
//! * the FNV-1a 64 checksum of the 128 table bytes in C declaration order,
//!   as printed by that C dumper,
//! * structural properties (`VLCElem` size/align/offsets, the literal
//!   `LEN2`/`LEN4`/`LEN5` macro expansion, Kraft sum 1, the 16 symbols
//!   being a permutation of `0x0..=0xF`, prefix-consistency of the flat
//!   table, and a full decode round-trip through the real
//!   `GetBitContext` consumer path),
//! * a runtime oracle: walk `PATH` for a real ffmpeg/ffprobe (skipping the
//!   workspace's own `target` CLI binaries and any build whose `-version`
//!   mentions "rustmpeg"), then locate the 128 table bytes for byte inside
//!   that binary (the same technique as `oracle_video_h264data`).
//!
//! # Documented limits
//!
//! * `hq_common.c` defines no functions, so there is no per-call decode
//!   transcript to diff; the byte-for-byte binary search is the strongest
//!   available ffmpeg oracle for a static table (ffmpeg ships no HQ encoder
//!   to generate fresh codewords).
//! * Only the `{ sym, len }` view of the C `VLCElem` union is modelled; the
//!   run-length view is unused by this table.

// Casts mirror the C integer types (i16 sym/len <-> u8 byte view); values
// are truncated exactly like C.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::io::Read;
use std::path::Path;
use std::process::Command;

use rustmpeg_bitstream::reader::GetBitContext;

/// FNV-1a 64 of the 128 table bytes (`ff_hq_cbp_vlc`), printed by the
/// gcc-compiled release/9.1 `hq_common.c` dumper.
const C_DUMP_FNV1A64: u64 = 0xbf2e_a2b4_e667_1775;
const C_DUMP_LEN: usize = 128;

/// `ff_hq_cbp_vlc` as 128 little-endian bytes: 32 x { int16 sym; int16 len }.
/// Dumped by gcc 15.2.0 (ucrt64) from the verbatim release/9.1 source.
const FF_HQ_CBP_VLC_HEX: &str = concat!(
    // LEN2(0xF): 8 x (0xFF, 2)
    "ff000200ff000200ff000200ff000200ff000200ff000200ff000200ff000200",
    // LEN4(0x0), LEN4(0xE), LEN4(0xD), LEN4(0xB): 2 x each
    "0000040000000400",
    "ee000400ee000400",
    "dd000400dd000400",
    "bb000400bb000400",
    // LEN4(0x7), LEN4(0x3), LEN4(0xC), LEN4(0x5), LEN4(0xA): 2 x each
    "7700040077000400",
    "3300040033000400",
    "cc000400cc000400",
    "5500040055000400",
    "aa000400aa000400",
    // LEN5(0x9), LEN5(0x6), LEN5(0x1), LEN5(0x2), LEN5(0x4), LEN5(0x8): 1 x each
    "99000500",
    "66000500",
    "11000500",
    "22000500",
    "44000500",
    "88000500",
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

/// The Rust table serialized exactly as the C compiler lays it out:
/// little-endian `int16 sym` then `int16 len` per entry.
fn vlcelem_bytes(t: &[rustmpeg_codecs_video::hq_common::VLCElem]) -> Vec<u8> {
    let mut v = Vec::with_capacity(t.len() * 4);
    for e in t {
        v.extend_from_slice(&e.sym.to_le_bytes());
        v.extend_from_slice(&e.len.to_le_bytes());
    }
    v
}

/// The 16 codewords of the table, MSB-first, derived independently from the
/// C macro expansion: `(code value, length, symbol)`. `00` -> 0xF, then the
/// nine 4-bit codes, then the six 5-bit codes.
const CODES: [(u32, i32, i16); 16] = [
    (0b00, 2, 0xF),
    (0b0100, 4, 0x0),
    (0b0101, 4, 0xE),
    (0b0110, 4, 0xD),
    (0b0111, 4, 0xB),
    (0b1000, 4, 0x7),
    (0b1001, 4, 0x3),
    (0b1010, 4, 0xC),
    (0b1011, 4, 0x5),
    (0b1100, 4, 0xA),
    (0b11010, 5, 0x9),
    (0b11011, 5, 0x6),
    (0b11100, 5, 0x1),
    (0b11101, 5, 0x2),
    (0b11110, 5, 0x4),
    (0b11111, 5, 0x8),
];

/// Pack `CODES` MSB-first into a byte buffer (the HQ CBP bitstream).
fn pack_codewords() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    for &(code, len, _) in &CODES {
        acc = (acc << len) | u64::from(code);
        nbits += len as u32;
        while nbits >= 8 {
            nbits -= 8;
            buf.push((acc >> nbits) as u8);
        }
    }
    if nbits > 0 {
        buf.push((acc << (8 - nbits)) as u8);
    }
    buf
}

#[test]
fn tables_match_c_source_hex() {
    use rustmpeg_codecs_video::hq_common::{FF_HQ_CBP_VLC, HQ_CBP_VLC_BITS, VLCElem};

    // Type / layout must match the C VLCElem union member exactly.
    assert_eq!(core::mem::size_of::<VLCElem>(), 4);
    assert_eq!(core::mem::align_of::<VLCElem>(), 2);
    assert_eq!(core::mem::offset_of!(VLCElem, sym), 0);
    assert_eq!(core::mem::offset_of!(VLCElem, len), 2);

    // Root width and entry count.
    assert_eq!(HQ_CBP_VLC_BITS, 5);
    assert_eq!(FF_HQ_CBP_VLC.len(), 1 << HQ_CBP_VLC_BITS);
    assert_eq!(FF_HQ_CBP_VLC.len(), 32);

    let bytes = vlcelem_bytes(&FF_HQ_CBP_VLC);
    assert_eq!(bytes.len(), C_DUMP_LEN);
    assert_eq!(bytes, hex_bytes(FF_HQ_CBP_VLC_HEX));
}

#[test]
fn fnv1a64_checksum_matches_c_dump() {
    let bytes = vlcelem_bytes(&rustmpeg_codecs_video::hq_common::FF_HQ_CBP_VLC);
    assert_eq!(bytes.len(), C_DUMP_LEN);
    assert_eq!(fnv1a64(&bytes), C_DUMP_FNV1A64);
}

#[test]
fn table_properties() {
    let t = &rustmpeg_codecs_video::hq_common::FF_HQ_CBP_VLC;

    // Every entry: sym is the duplicated nibble s << 4 | s (s in 0..=15),
    // len is 2, 4 or 5.
    for (i, e) in t.iter().enumerate() {
        let s = i32::from(e.sym);
        assert!((0..=0xFF).contains(&s), "entry {i} sym out of range");
        assert_eq!(s % 17, 0, "entry {i} sym {s} is not s<<4|s");
        let n = s / 17;
        assert!(n < 16, "entry {i} nibble {n} out of range");
        assert_eq!(s, (n << 4) | n, "entry {i} sym {s} != duplicated nibble");
        assert!((2..=5).contains(&e.len), "entry {i} len {} out of range", e.len);
    }

    // Prefix-consistency: entry i covers every 5-bit pattern whose top
    // len_i bits equal i's; all of them must map to the same (sym, len).
    for (i, &e) in t.iter().enumerate() {
        let shift = 5u32 - e.len as u32;
        let code = (i as u32) >> shift;
        for (j, &ej) in t.iter().enumerate() {
            if ((j as u32) >> shift) == code {
                assert_eq!(ej, e, "prefix inconsistency: {i} vs {j}");
            }
        }
    }

    // Distinct codes: 16 of them, Kraft sum 1 (sum of 2^(5-len) == 32),
    // each replicated over exactly 2^(5-len) entries.
    let mut distinct: Vec<(i16, i16)> = Vec::new();
    for e in t {
        if !distinct.contains(&(e.sym, e.len)) {
            distinct.push((e.sym, e.len));
        }
    }
    assert_eq!(distinct.len(), 16, "expected 16 distinct codewords");
    let mut kraft_times_32 = 0u32;
    for &(sym, len) in &distinct {
        let slots = 1u32 << (5 - i32::from(len));
        kraft_times_32 += slots;
        let count = t.iter().filter(|e| e.sym == sym && e.len == len).count() as u32;
        assert_eq!(count, slots, "symbol 0x{sym:02x} len {len} replicated {count}x, want {slots}x");
    }
    assert_eq!(kraft_times_32, 32, "Kraft sum must be 1 (complete code)");

    // The 16 symbols are exactly { s << 4 | s : s in 0..=15 }.
    let mut syms: Vec<i16> = distinct.iter().map(|&(s, _)| s).collect();
    syms.sort_unstable();
    let expected: Vec<i16> = (0..16).map(|s| (s as i16) << 4 | s as i16).collect();
    assert_eq!(syms, expected);
}

#[test]
fn decode_roundtrip_via_getbitcontext() {
    use rustmpeg_codecs_video::hq_common::{FF_HQ_CBP_VLC, HQ_CBP_VLC_BITS};

    // Mirror the HQ/HQA consumer (hq_hqa.c get_cbp): peek 5 bits, index the
    // table, return sym, skip len. Decode the concatenated codewords and
    // check the symbol stream and the exact bit consumption.
    let buf = pack_codewords();
    let mut gb = GetBitContext::init_get_bits(&buf);
    let mut out: Vec<i16> = Vec::new();
    for _ in 0..CODES.len() {
        let idx = gb.show_bits(HQ_CBP_VLC_BITS as i32) as usize & 31;
        let e = FF_HQ_CBP_VLC[idx];
        gb.skip_bits(i32::from(e.len));
        out.push(e.sym);
    }
    let want: Vec<i16> = CODES.iter().map(|&(_, _, sym)| sym << 4 | sym).collect();
    assert_eq!(out, want);
    let total_bits: i32 = CODES.iter().map(|&(_, len, _)| len).sum();
    assert_eq!(gb.get_bits_count(), total_bits);
    assert_eq!(total_bits, 68); // 2 + 9*4 + 6*5

    // Exhaustive: every one of the 32 peek patterns decodes to an entry whose
    // (sym, len) is a real codeword from the independent derivation, and the
    // top len bits of the peek equal that codeword.
    for idx in 0..32u32 {
        let e = FF_HQ_CBP_VLC[idx as usize];
        let shift = 5u32 - e.len as u32;
        let code = idx >> shift;
        let matched = CODES
            .iter()
            .any(|&(c, l, sym)| l == i32::from(e.len) && c == code && (sym << 4 | sym) == e.sym);
        assert!(
            matched,
            "peek {idx:05b} -> (0x{:02x}, {}) is not a real codeword",
            e.sym, e.len
        );
    }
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

    let needle = vlcelem_bytes(&rustmpeg_codecs_video::hq_common::FF_HQ_CBP_VLC);
    assert_eq!(needle, hex_bytes(FF_HQ_CBP_VLC_HEX));

    let needles: [&[u8]; 1] = [&needle];
    let names = ["ff_hq_cbp_vlc"];
    let found = binary_contains_all(&bin, &needles).expect("read oracle binary");
    for (name, &ok) in names.iter().zip(&found) {
        assert!(ok, "{name} not found in {}", bin.display());
    }
}
