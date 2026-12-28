//! Oracle differential for `rustmpeg_filter::perlin` (libavfilter/perlin.c,
//! FFmpeg release/9.1).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/perlin_oracle.txt` is the verbatim transcript
//! of a C harness that `#include`s the **verbatim** upstream `perlin.c` (so
//! the file-scope static `ken_permutations[]` table is visible) and links the
//! release/9.1 static `libavutil.a` for `av_lfg_init()` /
//! `av_get_random_seed()` (`av_lfg_get()` is a static inline in
//! `libavutil/lfg.h`):
//!
//! ```text
//! gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
//!     -o /tmp/opencode/perlin/harness harness.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lpthread
//! /tmp/opencode/perlin/harness > ../fixtures/perlin_oracle.txt
//! ```
//!
//! (`/home/vscode/ffmpeg9` is the release/9.1 tree at git `08fe207`; the
//! committed `tests/oracle_filter_perlin/perlin.c` / `perlin.h` are
//! byte-identical to the GitHub release/9.1 fetch, sha256
//! `20871a6a…` / `8c131d37…`.)  Re-running the harness and diffing against
//! the fixture re-verifies it byte-for-byte (the transcript is deterministic:
//! only the `KEN` and `SEED` random modes are exercised, both pure integer
//! state).
//!
//! # Coverage
//!
//! 24 cases x 24 fixed points = 576 `ff_perlin_get()` results plus 24 full
//! 512-byte permutation tables, all checked bit-for-bit:
//!
//! * `KEN` mode (14 cases): period -1 / 0 / 0.5 / 1 / 2 / 2.5 / 256 / 1000 /
//!   -3.7 (fractional and negative periods exercise the C `inc()` double→int
//!   truncation and the `fmod` wrap), octaves 0 / -1 (NaN), 1..8, persistence
//!   0 / negative / 0.5 / 0.75 / 0.9 / 1.0.
//! * `SEED` mode (10 cases): seeds 0 / 1 / 3 / 7 / 42 / 99 / 123456789 /
//!   0x80000000 / 0xDEADBEEF / 0xFFFFFFFF (exercises the MD5-seeded LFG
//!   Fisher-Yates shuffle), same period/octave/persistence spread.
//! * Points: origin, +/-0.0, unit and half corners, negative coordinates,
//!   lattice boundaries 255.999/256/257, 1e6, 1e-300, pi/e/sqrt2,
//!   12345.6789, near-1 fractions.
//!
//! Rust-only tests additionally cover the non-deterministic `RANDOM` mode
//! (doubled-permutation invariant + finiteness), the `FFPerlinRandomMode`
//! int round-trip / normalisation, and the zeroed-context NaN path.
//!
//! # Fixture format
//!
//! Line-oriented; every double is 16 hex digits of raw IEEE-754 bits so the
//! Rust replay never parses decimal floats:
//!
//! ```text
//! VER 9.1
//! CASE <name> <period_hex> <octaves> <persistence_hex> <mode> <seed> <ret>
//! PERM <1024 hex chars>            the 512 permutation bytes
//! PT <x_hex> <y_hex> <z_hex> <res_hex>
//! ENDCASE
//! END
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::unreadable_literal
)]

use rustmpeg_filter::perlin::{
    ff_perlin_get, ff_perlin_init, FFPerlin, FFPerlinRandomMode,
};

const ORACLE: &str = include_str!("fixtures/perlin_oracle.txt");

/// Parse a 16-digit hex raw-bits token into a `u64`.
fn u64_hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad hex {s:?}: {e}"))
}

/// Replay every fixture record through the Rust port, checking the init
/// return code, the stored context fields, all 512 permutation bytes and
/// every `ff_perlin_get()` result bit-for-bit.
#[test]
fn replay_oracle() {
    let mut lines = ORACLE.lines();
    assert_eq!(lines.next(), Some("VER 9.1"), "fixture header");

    let mut cases = 0usize;
    let mut points = 0usize;
    loop {
        let line = lines.next().expect("unexpected EOF in fixture");
        if line == "END" {
            break;
        }
        let mut it = line.split(' ');
        match it.next().unwrap() {
            "CASE" => {
                let name = it.next().unwrap();
                let period = u64_hex(it.next().unwrap());
                let octaves: i32 = it.next().unwrap().parse().unwrap();
                let persistence = u64_hex(it.next().unwrap());
                let mode: i32 = it.next().unwrap().parse().unwrap();
                let seed: u32 = it.next().unwrap().parse().unwrap();
                let ret: i32 = it.next().unwrap().parse().unwrap();
                assert!(it.next().is_none(), "trailing tokens on CASE {name}");

                let mut perlin = FFPerlin::default();
                let got = ff_perlin_init(
                    &mut perlin,
                    f64::from_bits(period),
                    octaves,
                    f64::from_bits(persistence),
                    FFPerlinRandomMode::from_i32(mode),
                    seed,
                );
                assert_eq!(got, ret, "case {name}: ff_perlin_init return");
                assert_eq!(perlin.period.to_bits(), period, "case {name}: period field");
                assert_eq!(perlin.octaves, octaves, "case {name}: octaves field");
                assert_eq!(
                    perlin.persistence.to_bits(),
                    persistence,
                    "case {name}: persistence field"
                );
                assert_eq!(
                    perlin.random_mode,
                    FFPerlinRandomMode::from_i32(mode),
                    "case {name}: random_mode field"
                );
                assert_eq!(perlin.random_seed, seed, "case {name}: random_seed field");
                cases += 1;

                let perm_line = lines.next().expect("EOF before PERM");
                let perm_hex = perm_line
                    .strip_prefix("PERM ")
                    .unwrap_or_else(|| panic!("expected PERM, got {perm_line:?}"));
                assert_eq!(perm_hex.len(), 1024, "case {name}: PERM length");
                let mut expected_perm = [0u8; 512];
                for (i, slot) in expected_perm.iter_mut().enumerate() {
                    *slot = u8::from_str_radix(&perm_hex[2 * i..2 * i + 2], 16)
                        .unwrap_or_else(|e| panic!("case {name}: bad PERM byte {i}: {e}"));
                }
                assert_eq!(
                    perlin.permutations, expected_perm,
                    "case {name}: permutation table mismatch"
                );

                loop {
                    let pt_line = lines.next().expect("EOF before ENDCASE");
                    if pt_line == "ENDCASE" {
                        break;
                    }
                    let rest = pt_line
                        .strip_prefix("PT ")
                        .unwrap_or_else(|| panic!("expected PT, got {pt_line:?}"));
                    let mut pit = rest.split(' ');
                    let x = u64_hex(pit.next().unwrap());
                    let y = u64_hex(pit.next().unwrap());
                    let z = u64_hex(pit.next().unwrap());
                    let res = u64_hex(pit.next().unwrap());
                    assert!(pit.next().is_none(), "trailing tokens on PT {pt_line}");

                    let got = ff_perlin_get(&perlin, f64::from_bits(x), f64::from_bits(y), f64::from_bits(z));
                    assert_eq!(
                        got.to_bits(),
                        res,
                        "case {name}: ff_perlin_get({:?}, {:?}, {:?}) = {:?}, want {:?}",
                        f64::from_bits(x),
                        f64::from_bits(y),
                        f64::from_bits(z),
                        got,
                        f64::from_bits(res)
                    );
                    points += 1;
                }
            }
            other => panic!("unexpected fixture line: {other:?}"),
        }
    }

    assert_eq!(cases, 24, "fixture case count");
    assert_eq!(points, 576, "fixture point count");
}

/// `FF_PERLIN_RANDOM_MODE_RANDOM` reseeds from OS entropy: the LFG shuffle
/// must still produce a valid doubled permutation of `0..=255` and the
/// generator must return finite values.  (The seed itself is non-deterministic
/// by design, so it is not compared against a fixture.)
#[test]
fn random_mode_smoke() {
    let mut perlin = FFPerlin::default();
    let ret = ff_perlin_init(
        &mut perlin,
        -1.0,
        4,
        0.5,
        FFPerlinRandomMode::Random,
        12345,
    );
    assert_eq!(ret, 0, "random-mode init return");

    let mut counts = [0u32; 256];
    for &b in &perlin.permutations {
        counts[usize::from(b)] += 1;
    }
    for (v, &c) in counts.iter().enumerate() {
        assert_eq!(c, 2, "random-mode permutation byte {v} occurs {c} times, want 2");
    }

    for &(x, y, z) in &[
        (0.0, 0.0, 0.0),
        (1.5, -2.5, 3.5),
        (1000.0, -1000.0, 0.5),
        (-0.5, 0.25, -0.125),
    ] {
        let v = ff_perlin_get(&perlin, x, y, z);
        assert!(v.is_finite(), "random-mode value {v} at ({x}, {y}, {z}) is not finite");
    }
}

/// A zeroed `FFPerlin` (C static storage) has `octaves == 0`, so
/// `ff_perlin_get()` skips the loop and returns the C `0.0 / 0.0` NaN.
#[test]
fn default_context_is_nan() {
    let perlin = FFPerlin::default();
    assert_eq!(perlin.octaves, 0);
    assert_eq!(perlin.period.to_bits(), 0);
    assert_eq!(perlin.persistence.to_bits(), 0);
    assert_eq!(perlin.random_mode, FFPerlinRandomMode::Random);
    assert_eq!(perlin.random_seed, 0);
    let v = ff_perlin_get(&perlin, 0.0, 0.0, 0.0);
    assert!(v.is_nan(), "default context must yield NaN, got {v}");
}

/// `FFPerlinRandomMode` int round-trip and out-of-range normalisation: the C
/// `else` branch (LFG shuffle with the caller's seed) catches every value
/// that is not `KEN`/`RANDOM`, so unknown ints normalise to `Seed`.
#[test]
fn enum_roundtrip() {
    for v in 0..=3 {
        assert_eq!(FFPerlinRandomMode::from_i32(v).to_i32(), v);
    }
    assert_eq!(FFPerlinRandomMode::from_i32(0), FFPerlinRandomMode::Random);
    assert_eq!(FFPerlinRandomMode::from_i32(1), FFPerlinRandomMode::Ken);
    assert_eq!(FFPerlinRandomMode::from_i32(2), FFPerlinRandomMode::Seed);
    assert_eq!(FFPerlinRandomMode::from_i32(3), FFPerlinRandomMode::Nb);
    for v in [4, -1, i32::MAX, i32::MIN, 100] {
        assert_eq!(
            FFPerlinRandomMode::from_i32(v),
            FFPerlinRandomMode::Seed,
            "from_i32({v}) must normalise to Seed"
        );
    }
}

/// `KEN` mode copies the fixed 256-byte table twice; spot-check the first
/// and last entries against the upstream `ken_permutations[]`.
#[test]
fn ken_table_symmetric() {
    let mut perlin = FFPerlin::default();
    let ret = ff_perlin_init(
        &mut perlin,
        -1.0,
        1,
        1.0,
        FFPerlinRandomMode::Ken,
        0,
    );
    assert_eq!(ret, 0);
    assert_eq!(&perlin.permutations[..256], &perlin.permutations[256..]);
    assert_eq!(perlin.permutations[0], 151);
    assert_eq!(perlin.permutations[1], 160);
    assert_eq!(perlin.permutations[254], 156);
    assert_eq!(perlin.permutations[255], 180);
}
