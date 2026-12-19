//! Oracle batch 20 for `libavutil/log2_tab.c`, `timecode_internal.c`,
//! `version.c` and `xga_font_data.c` (release/9.1).
//!
//! Oracle sources:
//! * `log2_tab.c` / `xga_font_data.c`: a C harness compiling the upstream
//!   files and printing the FNV-1a 64 hash of `ff_log2_tab`, `cga_font` and
//!   `vga16_font`; the port compares its tables byte for byte through the same
//!   hash.
//! * `timecode_internal.c`: the upstream function compiled together with the
//!   real `av_cmp_q` from `rational.h`; `fixtures/timecode_set_smpte_oracle.txt`
//!   has 256 deterministic cases `(tcsmpte, rate, prevent_df, skip_field)`
//!   covering all-ones/all-zero/BCD-invalid/random words and 15 rates
//!   (including 50/1, 30000/1001, negative and 1/0).
//! * `version.c`: `ffmpeg -version` of the system 9.1 binary prints
//!   `libavutil 61. 19.100`; the test parses that line and compares it with
//!   [`avutil_version`], and checks that our `av_version_info()` is the `9.1`
//!   prefix of the oracle's packaging string.
//!
//! Limits: `avutil_configuration()` cannot reproduce configure's command line
//! in a Rust build (documented in the module), so only its shape is checked.
//! The registry snapshot's `version.h` has since moved to 61.21.102 (see
//! `version.rs`); the released 9.1 oracle is the reference used here.

use rustmpeg_util::char::FF_LOG2_TAB;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::timecode::ff_timecode_set_smpte;
use rustmpeg_util::version::{
    av_version_info, avutil_configuration, avutil_license, avutil_version, AV_UTIL_FFVERSION,
    FFMPEG_LICENSE, FFMPEG_VERSION, LIBAVUTIL_VERSION, LIBAVUTIL_VERSION_INT,
    LIBAVUTIL_VERSION_MAJOR, LIBAVUTIL_VERSION_MICRO, LIBAVUTIL_VERSION_MINOR,
};
use rustmpeg_util::xga_font_data::{avpriv_cga_font_get, avpriv_vga16_font_get};

/// FNV-1a 64, the hash the C oracle dumps.
fn fnv(it: impl Iterator<Item = u8>) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for b in it {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

#[test]
fn log2_tab_matches_c_table() {
    // Hash of upstream ff_log2_tab[256].
    assert_eq!(fnv(FF_LOG2_TAB.iter().copied()), 0xc4f9_3181_6263_fac5);

    assert_eq!(FF_LOG2_TAB[0], 0);
    for i in 1..256usize {
        let v = u32::from(FF_LOG2_TAB[i]);
        assert!(
            (1u32 << v) <= i as u32 && (i as u32) < (1u32 << (v + 1)),
            "FF_LOG2_TAB[{i}] = {v} is not floor(log2({i}))"
        );
    }
}

const TIMECODE_FIXTURE: &str = include_str!("fixtures/timecode_set_smpte_oracle.txt");

#[test]
fn timecode_set_smpte_matches_c_oracle() {
    let mut cases = 0;
    for (lineno, line) in TIMECODE_FIXTURE.lines().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f.len(), 10, "fixture line {}", lineno + 1);
        let tcsmpte: u32 = f[0].parse().unwrap();
        let rate = AVRational::new(f[1].parse().unwrap(), f[2].parse().unwrap());
        let prevent_df = f[3] != "0";
        let skip_field = f[4] != "0";
        let want: Vec<u32> = f[5..].iter().map(|x| x.parse().unwrap()).collect();

        let got = ff_timecode_set_smpte(rate, tcsmpte, prevent_df, skip_field);
        assert_eq!(
            vec![got.0, got.1, got.2, got.3, got.4],
            want,
            "line {}: tcsmpte={tcsmpte} rate={}/{} prevent_df={prevent_df} skip_field={skip_field}",
            lineno + 1,
            rate.num,
            rate.den
        );
        cases += 1;
    }
    assert_eq!(cases, 256);
}

#[test]
fn version_constants_match_release() {
    assert_eq!(LIBAVUTIL_VERSION_MAJOR, 61);
    assert_eq!(LIBAVUTIL_VERSION_MINOR, 19);
    assert_eq!(LIBAVUTIL_VERSION_MICRO, 100);
    assert_eq!(
        LIBAVUTIL_VERSION_INT,
        61 << 16 | 19 << 8 | 100,
        "LIBAVUTIL_VERSION_INT"
    );
    assert_eq!(avutil_version(), LIBAVUTIL_VERSION_INT as u32);
    let v = avutil_version();
    assert_eq!(
        (v >> 16, (v >> 8) & 0xff, v & 0xff),
        (61, 19, 100),
        "AV_VERSION_MAJOR/MINOR/MICRO"
    );
    assert_eq!(
        LIBAVUTIL_VERSION,
        format!(
            "{}.{}.{}",
            LIBAVUTIL_VERSION_MAJOR, LIBAVUTIL_VERSION_MINOR, LIBAVUTIL_VERSION_MICRO
        )
    );

    assert_eq!(FFMPEG_VERSION, "9.1");
    assert_eq!(av_version_info(), FFMPEG_VERSION);
    assert_eq!(
        AV_UTIL_FFVERSION,
        format!("FFmpeg version {FFMPEG_VERSION}")
    );
    assert!(!avutil_configuration().is_empty());
    assert!(avutil_license().starts_with("libavutil license: "));
    assert!(avutil_license().ends_with(FFMPEG_LICENSE));
}

/// `ffmpeg -version` text of a candidate binary.
fn version_text(bin: &std::path::Path) -> Option<String> {
    let out = std::process::Command::new(bin)
        .arg("-version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg. Cargo prepends the workspace `target/debug`
/// directory to `PATH` when running tests, so candidates whose `-version`
/// mentions "rustmpeg" (this port's own CLI) are skipped. `ORACLE_FFMPEG`
/// overrides the choice.
fn system_ffmpeg() -> Option<(std::path::PathBuf, String)> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        let p = std::path::PathBuf::from(p);
        let text = version_text(&p)?;
        return Some((p, text));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in ["ffmpeg.exe", "ffmpeg"] {
            let candidate = dir.join(filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some((candidate, text));
            }
        }
    }
    None
}

/// `ffmpeg -version` observable: the `libavutil 61. 19.100` line.
#[test]
fn avutil_version_matches_system_ffmpeg() {
    let Some((bin, text)) = system_ffmpeg() else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };

    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("libavutil"))
        .expect("ffmpeg -version has no libavutil line");
    let mut it = line.split_whitespace();
    assert_eq!(it.next(), Some("libavutil"));
    let major: u32 = it.next().unwrap().trim_end_matches('.').parse().unwrap();
    let minor_micro = it.next().unwrap();
    let (minor, micro) = minor_micro.split_once('.').unwrap();
    let oracle = (major << 16) | (minor.parse::<u32>().unwrap() << 8) | micro.parse::<u32>().unwrap();
    assert_eq!(
        avutil_version(),
        oracle,
        "oracle {} line: {line}",
        bin.display()
    );

    // The port names the release; the oracle package appends its own suffix.
    let first = text.lines().next().unwrap_or("");
    assert!(
        first.contains(&format!("version {FFMPEG_VERSION}")),
        "unexpected oracle banner: {first}"
    );
}

#[test]
fn xga_font_tables_match_c() {
    let cga = avpriv_cga_font_get();
    let vga = avpriv_vga16_font_get();
    assert_eq!(cga.len(), 2048);
    assert_eq!(vga.len(), 4096);
    // FNV-1a 64 of upstream cga_font / vga16_font.
    assert_eq!(fnv(cga.iter().copied()), 0x7278_01c8_bcfb_bbac);
    assert_eq!(fnv(vga.iter().copied()), 0x4c29_e6bf_88a7_0c5f);

    // First CGA glyph (NUL) as written in xga_font_data.c.
    let first_glyph: [u8; 16] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x81, 0xa5, 0x81, 0xbd, 0x99, 0x81,
        0x7e,
    ];
    assert_eq!(cga[..16], first_glyph[..]);
    // First VGA16 glyph is blank.
    assert!(vga[..16].iter().all(|&b| b == 0));
}
