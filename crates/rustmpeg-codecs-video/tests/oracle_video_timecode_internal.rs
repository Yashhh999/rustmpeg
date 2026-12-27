//! Oracle tests for `libavcodec/timecode_internal.c` (FFmpeg release/9.1).
//!
//! Upstream, `libavcodec/timecode_internal.c` is a one-line shim that
//! `#include`s `libavutil/timecode_internal.c`; the port under test
//! (`rustmpeg_codecs_video::timecode_internal`) therefore transcribes the
//! two functions of that libavutil file:
//!
//! * `static unsigned bcd2uint(uint8_t bcd)`
//! * `void ff_timecode_set_smpte(unsigned *drop, unsigned *hh, unsigned *mm,
//!   unsigned *ss, unsigned *ff, AVRational rate, uint32_t tcsmpte,
//!   int prevent_df, int skip_field)`
//!
//! # Fixture provenance
//!
//! `timecode_internal/fixture.hex` holds 3769 deterministic cases generated
//! by a gcc 15.2.0 (MSYS2 ucrt64) harness that compiles the **verbatim**
//! upstream `bcd2uint` / `ff_timecode_set_smpte` together with the verbatim
//! `av_cmp_q` / `AVRational` from `libavutil/rational.h`. Each line is
//!
//! ```text
//! tcsmpte rate_num rate_den prevent_df skip_field drop hh mm ss ff
//! ```
//!
//! with every field lowercase hex (u32/i32 as 8 digits, flags as 2). The
//! cases cover:
//!
//! * edge words (all-zero, all-ones, every single bit, BCD extremes);
//! * an exhaustive BCD sweep (all 256 byte values in each of the 4 fields);
//! * a rate x flag cross product over 36 rates (24/25/29/30/31/48/50/60/
//!   100/120/150, 30000/1001, 24000/1001, 60000/1001, 1/1, 0/1, 1/0, 0/0,
//!   negative and INT_MIN rates) x 10 words x prevent_df x skip_field;
//! * 1000 xorshift64* random cases;
//! * the 256 cases of the existing `rustmpeg-util` compiled-C oracle
//!   (`crates/rustmpeg-util/tests/fixtures/timecode_set_smpte_oracle.txt`),
//!   re-emitted so this fixture is self-contained (74 of them overlap the
//!   random/sweep sections and all 74 agree).
//!
//! # Live CLI oracle
//!
//! The WSD (Wideband Single-bit Data) demuxer (`libavformat/wsddec.c`)
//! calls `av_timecode_make_smpte_tc_string2(..., avio_rb32(pb) &
//! 0x00ffffff, 1, 1)` and stores the result as the `playback_time` format
//! tag, so `ffprobe -show_format` on a crafted `.wsd` file exercises the
//! real `ff_timecode_set_smpte` end-to-end. The test crafts WSD files with
//! known 24-bit words and compares `playback_time` with the port.
//!
//! Candidates are walked from `PATH` (Cargo prepends the workspace
//! `target/debug`, so binaries whose `-version` mentions "rustmpeg" are
//! skipped); `ORACLE_FFMPEG` / `ORACLE_FFPROBE` override the search.
//!
//! # Documented limits
//!
//! * The WSD surface fixes rate=1/1, prevent_df=1, skip_field=1 and masks
//!   the word to 24 bits, so it only exercises the BCD decode path (no
//!   drop-frame, no field bit). Those paths are covered by the compiled-C
//!   fixture above.
//! * `prevent_df` / `skip_field` are `bool` in the port (the C code only
//!   tests them with `!x`); a C caller passing an `int` other than 0/1
//!   would get the same "true" semantics, which `bool` cannot represent.
//! * The C `int` rate components are `i32`; the fixture's hex fields are
//!   two's-complement and are cast back with `as i32`.

#![allow(clippy::doc_markdown)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::too_many_lines)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_util::rational::AVRational;

/// 3769 cases from the gcc-compiled verbatim-C oracle. See module docs.
const FIXTURE: &str = include_str!("timecode_internal/fixture.hex");
const FIXTURE_CASES: usize = 3769;

fn hex_u32(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad hex {s:?}: {e}"))
}

#[test]
fn fixture_matches_compiled_c_oracle() {
    let mut cases = 0usize;
    for (lineno, line) in FIXTURE.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f.len(), 10, "fixture line {} field count", lineno + 1);
        let tcsmpte = hex_u32(f[0]);
        let rate = AVRational::new(hex_u32(f[1]) as i32, hex_u32(f[2]) as i32);
        let prevent_df = hex_u32(f[3]) != 0;
        let skip_field = hex_u32(f[4]) != 0;
        let want = [
            hex_u32(f[5]),
            hex_u32(f[6]),
            hex_u32(f[7]),
            hex_u32(f[8]),
            hex_u32(f[9]),
        ];
        let got = rustmpeg_codecs_video::timecode_internal::ff_timecode_set_smpte(
            rate, tcsmpte, prevent_df, skip_field,
        );
        assert_eq!(
            [got.0, got.1, got.2, got.3, got.4],
            want,
            "line {}: tcsmpte={tcsmpte:#010x} rate={}/{} prevent_df={prevent_df} skip_field={skip_field}",
            lineno + 1, rate.num, rate.den
        );
        cases += 1;
    }
    assert_eq!(cases, FIXTURE_CASES, "fixture case count");
}

// ---------------------------------------------------------------------------
// live system ffprobe oracle (WSD demuxer -> playback_time)
// ---------------------------------------------------------------------------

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

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_timecode_internal_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Craft a minimal WSD file whose 24-bit `playback_time` word is `word`.
///
/// Layout (from `libavformat/wsddec.c` `wsd_read_header`):
/// * 0..4   "1bit" magic
/// * 8      version (0x01 < 0x10 -> text_offset=0x80, data_offset=0x800)
/// * 20..24 / 24..28  probe-only guards (must be >= 0x80)
/// * 32..36 big-endian playback time word (demuxer masks to 24 bits)
/// * 36..40 big-endian sample rate (must be non-zero for the probe)
/// * 44     channel count (must be non-zero for the probe)
/// * >= 0x800 bytes total (the header seeks to data_offset)
fn wsd_file(word: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; 4096];
    bytes[0..4].copy_from_slice(b"1bit");
    bytes[8] = 0x01;
    bytes[20..24].copy_from_slice(&0x0000_0080u32.to_be_bytes());
    bytes[24..28].copy_from_slice(&0x0000_0080u32.to_be_bytes());
    bytes[32..36].copy_from_slice(&(word & 0x00ff_ffff).to_be_bytes());
    bytes[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    bytes[44] = 0x02;
    bytes
}

/// Extract `"playback_time": "..."` from ffprobe's JSON output.
fn extract_playback_time(json: &str) -> Option<String> {
    let key = "\"playback_time\": \"";
    let start = json.find(key)? + key.len();
    let end = json[start..].find('"')? + start;
    Some(json[start..end].to_string())
}

/// 24-bit words probed through the live WSD demuxer.
const WSD_WORDS: [u32; 24] = [
    0x000000, 0x030201, 0x090909, 0x0a0a0a, 0x0f0f0f, 0x123456, 0x230201,
    0xffffff, 0x010000, 0x000100, 0x000001, 0x3f3f3f, 0x191919, 0x292929,
    0x393939, 0x999999, 0x00ff00, 0x010101, 0x101010, 0x202020, 0x000009,
    0x090000, 0x5a5a5a, 0x7f7f7f,
];

#[test]
fn live_ffprobe_wsd_playback_time() {
    let Some(ffprobe) = system_bin("ffprobe", "ORACLE_FFPROBE") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };
    let out = Command::new(&ffprobe)
        .arg("-version")
        .output()
        .expect("ffprobe -version");
    let version = String::from_utf8_lossy(&out.stdout);
    if !version.contains("9.1") {
        eprintln!("skipping: system ffprobe is not 9.1: {version}");
        return;
    }

    let dir = scratch_dir("wsd");
    let mut checked = 0usize;
    for word in WSD_WORDS {
        let path = dir.join(format!("tc_{word:06x}.wsd"));
        std::fs::write(&path, wsd_file(word)).unwrap();
        let out = Command::new(&ffprobe)
            .args(["-v", "error", "-show_format", "-of", "json"])
            .arg(&path)
            .output()
            .expect("spawn oracle ffprobe");
        assert!(
            out.status.success(),
            "oracle ffprobe failed for {word:#08x}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        // The file must be recognized as WSD, not probed as something else.
        assert!(
            stdout.contains("\"format_name\": \"wsd\""),
            "not demuxed as WSD for {word:#08x}: {stdout}"
        );
        let got = extract_playback_time(&stdout)
            .unwrap_or_else(|| panic!("no playback_time for {word:#08x}: {stdout}"));
        let (drop, hh, mm, ss, ff) =
            rustmpeg_codecs_video::timecode_internal::ff_timecode_set_smpte(
                AVRational::new(1, 1),
                word,
                true,
                true,
            );
        let sep = if drop != 0 { ';' } else { ':' };
        let expected = format!("{hh:02}:{mm:02}:{ss:02}{sep}{ff:02}");
        assert_eq!(got, expected, "word {word:#08x}");
        checked += 1;
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(checked, WSD_WORDS.len());
}
