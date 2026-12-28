//! Oracle tests for `palette` — `libavfilter/palette.c` + `palette.h`
//! (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! The four public helpers (`ff_linear_int_to_srgb_u8`,
//! `ff_srgb_u8_to_oklab_int`, `ff_oklab_int_to_srgb_u8`, `ff_lowbias32`)
//! plus the two file-static helpers (`cbrt01_int`, `div_round64`) are
//! pure integer functions with no CLI-visible surface of their own: the
//! `ffmpeg` CLI reaches them only through `palettegen` / `paletteuse`,
//! whose output also depends on the histogram, median-cut box
//! quantisation and k-d-tree nearest-colour search of those filters
//! (not part of `palette.c`).  The primary oracle is therefore a
//! gcc-compiled (`-O2 -fwrapv`) C harness that `#include`s the
//! **verbatim** release/9.1 `libavfilter/palette.c` (copied from the
//! release/9.1 tree at `/home/vscode/ffmpeg9`, commit `08fe207`,
//! byte-identical to the GitHub raw file) and drives ~232k
//! deterministic cases.  Including the `.c` reaches the file-static
//! `cbrt01_int()` / `div_round64()` for direct coverage.  Each case
//! embeds the exact input plus the C result; the Rust port is replayed
//! on the same inputs and compared field-for-field.
//!
//! The transcript was cross-validated three extra ways before being
//! embedded:
//!
//! 1. an independent Python re-implementation of all six functions
//!    (truncating division, `-fwrapv` i32/i64 wrapping) agrees on all
//!    232908 cases;
//! 2. the harness is byte-identical under `gcc -O0` / `-O2` / `-O3`
//!    (all `-fwrapv`);
//! 3. it is byte-identical under `-fsanitize=address,undefined
//!    -fno-sanitize-recover=all` — no undefined behaviour is exercised
//!    (the `int64_t` cube overflows are defined by `-fwrapv`).
//!
//! # Coverage of the 232908 cases
//!
//! * `ff_linear_int_to_srgb_u8`: `int32_t` boundaries (`INT32_MIN`,
//!   `INT32_MAX`, `-1`, `0`, `K`, `K+1`, ...), **exhaustive `[0; 65535]`**
//!   and 4096 splitmix64-random `int32_t` values.
//! * `ff_srgb_u8_to_oklab_int`: 14 specials (including `0xffffffff`,
//!   `0x12345678` — the alpha byte must be ignored), 11 channel sweeps
//!   over all 256 values (grays, r/g/b-only, r+max-g, r+max-b,
//!   max-r+g, max-g+b, r=g, g=b, r=b) and 4096 random `u32`.
//! * `ff_oklab_int_to_srgb_u8`: the round-trip of every sRGB case above,
//!   a 12³ grid of extreme `Lab` values (`INT32_MIN/MAX`, ±1e6, ±65536,
//!   ±65535, ±1, 0, 1, 100, 65535, 65536) and 4096 random `Lab`
//!   triples — these exercise the `-fwrapv` `int64_t` cube overflow and
//!   the `int64_t`→`int32_t` truncations.
//! * `ff_lowbias32`: 14 specials, **exhaustive `[0; 65535]`**, 4096
//!   random `u32`.
//! * `cbrt01_int`: `int32_t` boundaries, **exhaustive `[0; 65536]`**,
//!   4096 random `int32_t`.
//! * `div_round64`: a 15×15 grid of `int64_t` specials (`INT64_MIN`,
//!   `INT64_MAX`, ±2·K2, ±65536, ±65535, ±1, 0, 1, ±1e12) — including
//!   the `-fwrapv` `a ± b/2` overflow paths — plus 4096 random pairs
//!   (skipping the C-UB `b == 0` and `INT64_MIN / -1`).
//!
//! # Live FFmpeg 9.x
//!
//! [`live_ffmpeg_91_palettegen`] locates a real FFmpeg 9.x build (the
//! wave-1 static release/9.1 build at `/home/vscode/ffmpeg9-inst/bin`,
//! `/usr/local/bin/ffmpeg`, or any non-rustmpeg `ffmpeg` on `PATH`
//! whose `libavutil` is 61.x) and runs the `palettegen` filter on
//! embedded 16x16 rgb24 frames.  `palettegen`'s output is a 16x16
//! RGB32 image whose 256 pixels are the sorted palette entries
//! (`0xff000000 | ff_oklab_int_to_srgb_u8(avg)`), padded with the last
//! colour and with entry 255 = the reserved transparent "lime"
//! (`0x0000ff00`).  For a frame of ≤255 distinct colours every
//! median-cut box holds exactly one histogram ref, so each box average
//! is exactly `ff_srgb_u8_to_oklab_int(colour)` and the whole 1024-byte
//! output is predicted from the Rust port alone — an end-to-end
//! differential of both conversions through the real CLI.  It skips
//! gracefully when no 9.x build is present.
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -Wall -Wextra -I. -I/home/vscode/ffmpeg9 \
//!     -o harness harness.c
//! ./harness > transcript.txt
//! ```
//!
//! The harness (`harness.c`), the verbatim upstream sources
//! (`palette.c` / `palette.h`) and the independent Python
//! cross-check (`crosscheck.py`) live in the scratch directory
//! `/tmp/opencode/palette_oracle/`; the embedded fixture below is its
//! output (one case per line, `VER 9.1` header, `DONE <n>` footer).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::needless_raw_string_hashes,
    clippy::similar_names
)]

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_filter::palette::{
    cbrt01_int, div_round64, ff_linear_int_to_srgb_u8, ff_lowbias32, ff_oklab_int_to_srgb_u8,
    ff_srgb_u8_to_oklab_int, Lab,
};

/// The gcc-compiled verbatim-C harness transcript (see module docs).
const ORACLE: &str = include_str!("fixtures/oracle_filter_palette.txt");

/// Number of cases in the transcript (the `DONE` footer).
const NCASES: usize = 232908;

/// Replay the full C-harness transcript against the Rust port.
#[test]
fn oracle_palette_c_harness() {
    let mut lines = ORACLE.lines();
    assert_eq!(lines.next(), Some("VER 9.1"), "fixture header");
    let mut n = 0usize;
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("DONE ") {
            let done = rest.parse::<usize>().unwrap_or_else(|_| panic!("bad DONE line {line:?}"));
            assert_eq!(done, n, "DONE count");
            assert_eq!(n, NCASES, "case count");
            assert!(lines.next().is_none(), "trailing data after DONE");
            return;
        }
        let mut f = line.split(' ');
        let tag = f.next().unwrap_or_else(|| panic!("empty line"));
        match tag {
            "L" => {
                let x: i32 = f.next().unwrap().parse().unwrap();
                let want: u8 = f.next().unwrap().parse().unwrap();
                assert_eq!(ff_linear_int_to_srgb_u8(x), want, "L x={x}");
            }
            "S" => {
                let c = u32::from_str_radix(f.next().unwrap(), 16).unwrap();
                let lab = ff_srgb_u8_to_oklab_int(c);
                let want = Lab {
                    L: f.next().unwrap().parse().unwrap(),
                    a: f.next().unwrap().parse().unwrap(),
                    b: f.next().unwrap().parse().unwrap(),
                };
                assert_eq!(lab, want, "S c={c:08x}");
            }
            "I" => {
                let l: i32 = f.next().unwrap().parse().unwrap();
                let a: i32 = f.next().unwrap().parse().unwrap();
                let b: i32 = f.next().unwrap().parse().unwrap();
                let want = u32::from_str_radix(f.next().unwrap(), 16).unwrap();
                assert_eq!(
                    ff_oklab_int_to_srgb_u8(Lab { L: l, a, b }),
                    want,
                    "I L={l} a={a} b={b}"
                );
            }
            "W" => {
                let x = u32::from_str_radix(f.next().unwrap(), 16).unwrap();
                let want = u32::from_str_radix(f.next().unwrap(), 16).unwrap();
                assert_eq!(ff_lowbias32(x), want, "W x={x:08x}");
            }
            "C" => {
                let x: i32 = f.next().unwrap().parse().unwrap();
                let want: i32 = f.next().unwrap().parse().unwrap();
                assert_eq!(cbrt01_int(x), want, "C x={x}");
            }
            "D" => {
                let a: i64 = f.next().unwrap().parse().unwrap();
                let b: i64 = f.next().unwrap().parse().unwrap();
                let want: i64 = f.next().unwrap().parse().unwrap();
                assert_eq!(div_round64(a, b), want, "D a={a} b={b}");
            }
            other => panic!("unknown case tag {other:?} in {line:?}"),
        }
        n += 1;
    }
    panic!("fixture ended without DONE footer");
}

/// Spot checks pinned to the gcc-compiled verbatim-C transcript, so the
/// expected values are readable without the fixture.
#[test]
fn known_values() {
    // ff_srgb_u8_to_oklab_int — black/white/primaries/gray.
    assert_eq!(ff_srgb_u8_to_oklab_int(0x0000_0000), Lab { L: 0, a: 0, b: 0 });
    assert_eq!(ff_srgb_u8_to_oklab_int(0x00ff_ffff), Lab { L: 65535, a: 0, b: 0 });
    assert_eq!(ff_srgb_u8_to_oklab_int(0x00ff_0000), Lab { L: 41153, a: 14737, b: 8248 });
    assert_eq!(ff_srgb_u8_to_oklab_int(0x0000_ff00), Lab { L: 56782, a: -15328, b: 11764 });
    assert_eq!(ff_srgb_u8_to_oklab_int(0x0000_00ff), Lab { L: 29623, a: -2125, b: -20416 });
    assert_eq!(ff_srgb_u8_to_oklab_int(0x0080_8080), Lab { L: 39312, a: 0, b: 0 });
    // The alpha byte is ignored.
    assert_eq!(
        ff_srgb_u8_to_oklab_int(0x12ff_0000),
        ff_srgb_u8_to_oklab_int(0x00ff_0000)
    );
    assert_eq!(
        ff_srgb_u8_to_oklab_int(0xffff_ffff),
        ff_srgb_u8_to_oklab_int(0x00ff_ffff)
    );

    // ff_linear_int_to_srgb_u8 — clamps and the table interpolation.
    assert_eq!(ff_linear_int_to_srgb_u8(i32::MIN), 0);
    assert_eq!(ff_linear_int_to_srgb_u8(-1), 0);
    assert_eq!(ff_linear_int_to_srgb_u8(0), 0);
    assert_eq!(ff_linear_int_to_srgb_u8(1), 0);
    assert_eq!(ff_linear_int_to_srgb_u8(32768), 188);
    assert_eq!(ff_linear_int_to_srgb_u8(65534), 255);
    assert_eq!(ff_linear_int_to_srgb_u8(65535), 255);
    assert_eq!(ff_linear_int_to_srgb_u8(65536), 255);
    assert_eq!(ff_linear_int_to_srgb_u8(i32::MAX), 255);

    // cbrt01_int — clamps.
    assert_eq!(cbrt01_int(i32::MIN), 0);
    assert_eq!(cbrt01_int(-1), 0);
    assert_eq!(cbrt01_int(0), 0);
    assert_eq!(cbrt01_int(65535), 65535);
    assert_eq!(cbrt01_int(65536), 65535);
    assert_eq!(cbrt01_int(i32::MAX), 65535);

    // div_round64 — sign-aware rounding, including the -fwrapv
    // a ± b/2 overflow paths (INT64_MIN/MAX with b = K).
    assert_eq!(div_round64(0, 65535), 0);
    assert_eq!(div_round64(1, 65535), 0);
    assert_eq!(div_round64(32767, 65535), 0);
    assert_eq!(div_round64(32768, 65535), 1);
    assert_eq!(div_round64(65535, 65535), 1);
    assert_eq!(div_round64(65536, 65535), 1);
    assert_eq!(div_round64(-1, 65535), 0);
    assert_eq!(div_round64(-32767, 65535), 0);
    assert_eq!(div_round64(-32768, 65535), -1);
    assert_eq!(div_round64(-65535, 65535), -1);
    assert_eq!(div_round64(100, 3), 33);
    assert_eq!(div_round64(101, 3), 34);
    assert_eq!(div_round64(-100, 3), -33);
    assert_eq!(div_round64(-101, 3), -34);
    assert_eq!(div_round64(7, 2), 4);
    assert_eq!(div_round64(-7, 2), -4);
    assert_eq!(div_round64(7, -2), -4);
    assert_eq!(div_round64(-7, -2), 4);
    assert_eq!(div_round64(i64::MIN, 65535), 140739635871744);
    assert_eq!(div_round64(i64::MAX, 65535), -140739635871744);

    // ff_lowbias32 — known hash values.
    assert_eq!(ff_lowbias32(0), 0);
    assert_eq!(ff_lowbias32(1), 0x6889_90c0);
    assert_eq!(ff_lowbias32(0x1234_5678), 0xf5e7_1c96);
    assert_eq!(ff_lowbias32(0xffff_ffff), 0x6768_824a);
}

/// sRGB -> OkLab -> sRGB round-trip is within 1 LSB per channel (the
/// residual of the 16-bit EOTF / 9-bit OETF table quantisation).
/// Verified against the C harness over 762144 samples (max error 1).
#[test]
fn roundtrip_within_one_lsb() {
    fn check(c: u32) {
        let c2 = ff_oklab_int_to_srgb_u8(ff_srgb_u8_to_oklab_int(c));
        let dr = ((c >> 16) & 0xff) as i32 - ((c2 >> 16) & 0xff) as i32;
        let dg = ((c >> 8) & 0xff) as i32 - ((c2 >> 8) & 0xff) as i32;
        let db = (c & 0xff) as i32 - (c2 & 0xff) as i32;
        assert!(
            dr.abs() <= 1 && dg.abs() <= 1 && db.abs() <= 1,
            "round-trip c={c:06x} -> {c2:06x} (dr={dr} dg={dg} db={db})"
        );
    }
    // All (r, g) pairs with b = 0 and b = 255.
    for r in 0..256u32 {
        for g in 0..256u32 {
            check(r << 16 | g << 8);
            check(r << 16 | g << 8 | 0xff);
        }
    }
    // All grays.
    for v in 0..256u32 {
        check(v * 0x010101);
    }
    // splitmix64 sweep (same generator as the C harness).
    let mut st = 0x243f_6a88_85a3_08d3u64;
    for _ in 0..65536 {
        let z = sm_next(&mut st);
        check((z & 0xff_ffff) as u32);
    }
}

/// Locate a real FFmpeg 9.x build for the live oracle. The wave-1 static
/// release/9.1 build reports its branch-head hash (not "9.1"), so the
/// check is the `libavutil 61.x` library version. Returns `None` to skip.
fn ffmpeg_9_oracle() -> Option<(PathBuf, String)> {
    let mut cands: Vec<PathBuf> = Vec::new();
    cands.push(PathBuf::from("/home/vscode/ffmpeg9-inst/bin/ffmpeg"));
    cands.push(PathBuf::from("/usr/local/bin/ffmpeg"));
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe);
        if cand.components().any(|c| c.as_os_str() == "target") {
            continue;
        }
        cands.push(cand);
    }
    for cand in cands {
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let v = String::from_utf8_lossy(&out.stdout).to_string()
            + &String::from_utf8_lossy(&out.stderr);
        // Skip the workspace's own CLI (its `-version` mentions rustmpeg).
        if v.to_ascii_lowercase().contains("rustmpeg") {
            continue;
        }
        if v.contains("libavutil      61.") {
            return Some((cand, v));
        }
    }
    None
}

/// splitmix64 step (same generator/seed as the C harness).
fn sm_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// End-to-end differential through the real `palettegen` filter: the
/// 16x16 RGB32 output image is the sorted palette, each entry
/// `0xff000000 | ff_oklab_int_to_srgb_u8(ff_srgb_u8_to_oklab_int(c))`,
/// padded with the last colour, entry 255 = transparent lime
/// (`0x0000ff00`, the `reserve_transparent` slot).  Skips when no
/// FFmpeg 9.x build exists.
#[test]
fn live_ffmpeg_91_palettegen() {
    let Some((ffmpeg, version)) = ffmpeg_9_oracle() else {
        eprintln!("no FFmpeg 9.x build found; skipping live palette oracle");
        return;
    };
    eprintln!(
        "live palette oracle: {}",
        version.lines().next().unwrap_or("")
    );

    // Distinct-colour sets.  Every set has <= 255 colours so each
    // median-cut box holds exactly one histogram ref and the box average
    // is exactly the ref's OkLab.
    let mut sets: Vec<(&str, Vec<(u8, u8, u8)>)> = Vec::new();
    sets.push((
        "curated8",
        vec![
            (0, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (128, 128, 128),
            (12, 34, 56),
            (200, 100, 50),
        ],
    ));
    // 4 colours, each repeated 64 times (count weighting cancels).
    sets.push((
        "dup4",
        vec![(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)],
    ));
    // 16 and 255 distinct splitmix64 colours (255 = max_boxes before
    // the reserved transparency slot).
    for (name, want) in [("lcg16", 16usize), ("lcg255", 255usize)] {
        let mut st = 0x243f_6a88_85a3_08d3u64;
        let mut colors: Vec<(u8, u8, u8)> = Vec::new();
        while colors.len() < want {
            let z = sm_next(&mut st);
            let c = ((z >> 16) & 0xff_ffff) as u32;
            let col = ((c >> 16) as u8, (c >> 8) as u8, c as u8);
            if !colors.contains(&col) {
                colors.push(col);
            }
        }
        sets.push((name, colors));
    }

    const SIZE: &str = "16x16";
    let dir = std::env::temp_dir().join(format!("rustmpeg_palette_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, colors) in sets {
        // 16x16 rgb24 frame: pixel i = colors[i % n].
        let mut input = Vec::with_capacity(16 * 16 * 3);
        for i in 0..256 {
            let c = colors[i % colors.len()];
            input.extend_from_slice(&[c.0, c.1, c.2]);
        }
        let in_path = dir.join(format!("{name}_in.rgb"));
        let out_path = dir.join(format!("{name}_out.bgra"));
        std::fs::write(&in_path, &input).unwrap();
        let out = Command::new(&ffmpeg)
            .args([
                "-hide_banner", "-loglevel", "error", "-cpuflags", "0", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", SIZE, "-i",
            ])
            .arg(&in_path)
            .args([
                "-vf", "palettegen", "-f", "rawvideo", "-pix_fmt", "bgra",
            ])
            .arg(&out_path)
            .output()
            .expect("ffmpeg palettegen");
        assert!(
            out.status.success(),
            "{}: ffmpeg failed: {}",
            name,
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&out_path).unwrap();
        assert_eq!(bytes.len(), 1024, "{}: output size", name);

        // Expected palette: round-trip each colour through the Rust port,
        // sort ascending (palettegen's cmp_color), pad with the last
        // colour, entry 255 = reserved transparent lime.
        let mut exp: Vec<u32> = colors
            .iter()
            .map(|&(r, g, b)| {
                let c = 0xff00_0000u32 | ((r as u32) << 16) | ((g as u32) << 8) | u32::from(b);
                0xff00_0000 | ff_oklab_int_to_srgb_u8(ff_srgb_u8_to_oklab_int(c))
            })
            .collect();
        exp.sort();
        let last = *exp.last().unwrap();
        let want: Vec<u32> = (0..256)
            .map(|i| {
                if i < exp.len() {
                    exp[i]
                } else if i < 255 {
                    last
                } else {
                    0x0000_ff00
                }
            })
            .collect();
        let got: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, want, "{}: palette mismatch", name);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
