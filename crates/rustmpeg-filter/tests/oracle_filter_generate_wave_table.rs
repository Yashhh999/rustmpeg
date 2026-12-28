//! Oracle differential for `rustmpeg_filter::generate_wave_table`
//! (`libavfilter/generate_wave_table.c`, FFmpeg release/9.1).
//!
//! # Provenance
//!
//! `tests/fixtures/oracle_filter_generate_wave_table.txt` is the verbatim
//! transcript of a C harness that compiles the **verbatim** upstream
//! `generate_wave_table.c` (byte-identical to the GitHub release/9.1
//! fetch; copies live in `tests/oracle_filter_generate_wave_table/`)
//! against the configured FFmpeg 9.1 tree:
//!
//! ```text
//! gcc -O2 -fwrapv -ffp-contract=off \
//!     -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
//!     -o harness harness.c generate_wave_table.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lpthread
//! ./harness > ../fixtures/oracle_filter_generate_wave_table.txt
//! ```
//!
//! (gcc 12.2.0, x86-64; `/home/vscode/ffmpeg9` is the release/9.1 source
//! tree and `/home/vscode/ffmpeg9-inst` its static install.)  The harness
//! drives 954 deterministic cases: every `wave_type` x `sample_fmt` x
//! table size 0..4096 combination, a phase sweep (±π/2, ±π, ±3π/2, ±2π,
//! ±4π, tiny, huge, ±inf, NaN, uint32-wrap boundaries), a min/max sweep
//! (±0, equal, inverted, format-scale, ±1e308, subnormal, NaN/inf), the
//! `phase_offset` uint32 wrap, realistic vibrato/flanger/aphaser/chorus
//! caller profiles, and a 300-case splitmix64 sweep.  Each case dumps the
//! full output buffer (prefilled with `0xA5`, plus 16 trailing sentinel
//! bytes) so the Rust replay must match every byte and proves the function
//! writes exactly `table_size` elements.
//!
//! The transcript is deterministic across runs and byte-identical under
//! `-fsanitize=address,undefined`; with `-fsanitize=float-cast-overflow`
//! the only reports are the three intentional out-of-range casts (one
//! negative `phase_offset`, one `short`, one `int`) that the port models
//! with `cvttsd2si` semantics.
//!
//! # Fixture format
//!
//! ```text
//! VER 9.1
//! CASE <n>
//! wave <0=WAVE_SIN 1=WAVE_TRI>
//! fmt <1=S16 2=S32 3=FLT 4=DBL>
//! size <int table_size>
//! min <16 hex IEEE-754 bits>
//! max <16 hex IEEE-754 bits>
//! phase <16 hex IEEE-754 bits>
//! buf <hex: size*esize native-endian output bytes + 16 x 0xA5>
//! END
//! DONE <n>
//! ```
//!
//! # Regenerating
//!
//! ```text
//! cd tests/oracle_filter_generate_wave_table
//! gcc -O2 -fwrapv -ffp-contract=off \
//!     -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
//!     -o /tmp/opencode/gwt/harness harness.c generate_wave_table.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lpthread
//! /tmp/opencode/gwt/harness > ../fixtures/oracle_filter_generate_wave_table.txt
//! ```
//!
//! `sin()` is the platform libm on both sides, so the fixture is
//! bit-exact for the machine/glibc that produced it (same caveat as the
//! C oracle itself).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::doc_markdown
)]

use rustmpeg_filter::generate_wave_table::{WAVE_NB, WAVE_SIN, WAVE_TRI};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32,
};

const ORACLE: &str = include_str!("fixtures/oracle_filter_generate_wave_table.txt");

/// One C-harness case.  `buf` is the full pre-filled buffer dump:
/// `size * esize(fmt)` output bytes followed by 16 `0xA5` sentinel bytes.
struct Case {
    wave: i32,
    fmt: i32,
    size: i32,
    min: f64,
    max: f64,
    phase: f64,
    buf: Vec<u8>,
}

/// Decode a lowercase hex string (ignores non-hex characters).
fn unhex(s: &str) -> Vec<u8> {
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

struct Parser<'a> {
    lines: Vec<&'a str>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn next(&mut self) -> &'a str {
        let line = *self
            .lines
            .get(self.pos)
            .unwrap_or_else(|| panic!("unexpected end of fixture at line {}", self.pos));
        self.pos += 1;
        line
    }

    fn field(&mut self, tag: &str) -> i32 {
        let line = self.next();
        let v = line
            .strip_prefix(tag)
            .unwrap_or_else(|| panic!("expected {tag:?}, got {line:?}"));
        v.parse()
            .unwrap_or_else(|_| panic!("bad integer in {line:?}"))
    }

    fn bits(&mut self, tag: &str) -> f64 {
        let line = self.next();
        let v = line
            .strip_prefix(tag)
            .unwrap_or_else(|| panic!("expected {tag:?}, got {line:?}"));
        let bits = u64::from_str_radix(v, 16).unwrap_or_else(|_| panic!("bad hex in {line:?}"));
        f64::from_bits(bits)
    }
}

fn parse_fixture() -> Vec<Case> {
    let lines: Vec<&str> = ORACLE.lines().collect();
    let mut p = Parser { lines, pos: 0 };
    assert_eq!(p.next(), "VER 9.1", "fixture header");
    let mut cases = Vec::new();
    loop {
        let line = p.next();
        if let Some(n) = line.strip_prefix("DONE ") {
            let n = n.parse::<usize>().unwrap();
            assert_eq!(n, cases.len(), "DONE count");
            assert!(p.pos == p.lines.len(), "trailing data after DONE");
            return cases;
        }
        let idx = line
            .strip_prefix("CASE ")
            .unwrap_or_else(|| panic!("expected CASE, got {line:?}"));
        assert_eq!(idx.parse::<usize>().unwrap(), cases.len(), "case index");
        let wave = p.field("wave ");
        let fmt = p.field("fmt ");
        let size = p.field("size ");
        let min = p.bits("min ");
        let max = p.bits("max ");
        let phase = p.bits("phase ");
        let buf_line = p.next();
        let buf = unhex(
            buf_line
                .strip_prefix("buf ")
                .unwrap_or_else(|| panic!("expected buf, got {buf_line:?}")),
        );
        assert_eq!(p.next(), "END");
        cases.push(Case {
            wave,
            fmt,
            size,
            min,
            max,
            phase,
            buf,
        });
    }
}

fn esize(fmt: i32) -> usize {
    match fmt {
        AV_SAMPLE_FMT_S16 => 2,
        AV_SAMPLE_FMT_S32 | AV_SAMPLE_FMT_FLT => 4,
        AV_SAMPLE_FMT_DBL => 8,
        f => panic!("unexpected sample format {f}"),
    }
}

/// Lowercase hex of `bytes` (for debug output).
fn hex_slice(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

/// Byte-exact comparison that reports the first differing offset (the
/// buffers can be tens of KB, so a plain `assert_eq!` is not debuggable).
fn assert_bytes_eq(actual: &[u8], expected: &[u8], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: buffer length");
    for i in 0..actual.len() {
        if actual[i] != expected[i] {
            let lo = i.saturating_sub(8);
            let hi = (i + 8).min(expected.len());
            panic!(
                "{ctx}: first mismatch at byte {i}: expected {:02x}, got {:02x}\n  expected[{lo}..{hi}] = {}\n  actual  [{lo}..{hi}] = {}",
                expected[i],
                actual[i],
                hex_slice(&expected[lo..hi]),
                hex_slice(&actual[lo..hi]),
            );
        }
    }
}

#[test]
fn replay_c_harness_transcript() {
    let cases = parse_fixture();
    assert_eq!(cases.len(), 954, "fixture case count");
    for (idx, c) in cases.iter().enumerate() {
        let want_len = c.size.max(0) as usize * esize(c.fmt) + 16;
        assert_eq!(c.buf.len(), want_len, "case {idx}: dumped buffer length");
        let mut table = vec![0xA5u8; c.buf.len()];
        rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
            c.wave, c.fmt, &mut table, c.size, c.min, c.max, c.phase,
        );
        assert_bytes_eq(
            &table,
            &c.buf,
            &format!(
                "case {idx}: wave={} fmt={} size={} min={:016x} max={:016x} phase={:016x}",
                c.wave,
                c.fmt,
                c.size,
                c.min.to_bits(),
                c.max.to_bits(),
                c.phase.to_bits()
            ),
        );
    }
}

/// The exact SIN/DBL/8 table from the gcc build check (fixture case 0),
/// hardcoded so the replay cannot pass by construction.  Note sample 7 is
/// one ulp below sample 1 (`...3bce` vs `...3bcc`) — a sin() last-bit
/// canary.
#[test]
fn smoke_sine_double() {
    let mut table = vec![0u8; 64];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_SIN,
        AV_SAMPLE_FMT_DBL,
        &mut table,
        8,
        -1.0,
        1.0,
        0.0,
    );
    let want: [u64; 8] = [
        0x0000_0000_0000_0000, // 0.0
        0x3fe6_a09e_667f_3bcc, // sin(pi/4)
        0x3ff0_0000_0000_0000, // 1.0
        0x3fe6_a09e_667f_3bcc,
        0x3cb0_0000_0000_0000, // 2^-52 (sin(pi) rounding)
        0xbfe6_a09e_667f_3bcc,
        0xbff0_0000_0000_0000,
        0xbfe6_a09e_667f_3bce,
    ];
    for (i, w) in want.iter().enumerate() {
        let got = u64::from_ne_bytes(table[8 * i..8 * i + 8].try_into().unwrap());
        assert_eq!(got, *w, "sine sample {i}");
    }
}

/// TRI/DBL/4 == [0, 1, 0, -1] and TRI/S16/4 == [0, 1, 0, -1] (fixture
/// cases with min=-1, max=1, phase=0).
#[test]
fn smoke_triangle() {
    let mut table = vec![0u8; 32];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_TRI,
        AV_SAMPLE_FMT_DBL,
        &mut table,
        4,
        -1.0,
        1.0,
        0.0,
    );
    let want: [u64; 4] = [
        0x0000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbff0_0000_0000_0000,
    ];
    for (i, w) in want.iter().enumerate() {
        let got = u64::from_ne_bytes(table[8 * i..8 * i + 8].try_into().unwrap());
        assert_eq!(got, *w, "triangle sample {i}");
    }

    let mut table = vec![0u8; 8];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_TRI,
        AV_SAMPLE_FMT_S16,
        &mut table,
        4,
        -1.0,
        1.0,
        0.0,
    );
    assert_eq!(table, [0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xff, 0xff]);
}

/// `table_size == 0` writes nothing (C loop body never runs).
#[test]
fn zero_size_writes_nothing() {
    for fmt in [
        AV_SAMPLE_FMT_S16,
        AV_SAMPLE_FMT_S32,
        AV_SAMPLE_FMT_FLT,
        AV_SAMPLE_FMT_DBL,
    ] {
        let mut table = vec![0xA5u8; 64];
        rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
            WAVE_SIN, fmt, &mut table, 0, -1.0, 1.0, 0.0,
        );
        assert!(
            table.iter().all(|&b| b == 0xA5),
            "fmt {fmt}: zero-size call wrote to the buffer"
        );
    }
}

/// Unknown `wave_type` (>= WAVE_NB) hits the C `av_assert0(0)`.
#[test]
#[should_panic(expected = "av_assert0")]
fn invalid_wave_type_panics() {
    let mut table = [0u8; 8];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_NB,
        AV_SAMPLE_FMT_DBL,
        &mut table,
        1,
        -1.0,
        1.0,
        0.0,
    );
}

/// `AV_SAMPLE_FMT_U8` (0) is not handled by the C switch -> `av_assert0(0)`.
#[test]
#[should_panic(expected = "av_assert0")]
fn invalid_sample_fmt_panics() {
    let mut table = [0u8; 8];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_SIN, 0, &mut table, 1, -1.0, 1.0, 0.0,
    );
}

/// A too-short table panics on the bounds-checked store instead of
/// corrupting memory (C would write out of bounds).
#[test]
#[should_panic(expected = "out of range")]
fn short_table_panics() {
    let mut table = [0u8; 4];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_SIN,
        AV_SAMPLE_FMT_DBL,
        &mut table,
        1,
        -1.0,
        1.0,
        0.0,
    );
}

/// Negative `table_size` converts to a huge `uint32_t` in the C loop
/// condition (UB); the port keeps the wrapping value and panics on the
/// first out-of-bounds store.
#[test]
#[should_panic(expected = "out of range")]
fn negative_size_panics() {
    let mut table = [0u8; 8];
    rustmpeg_filter::generate_wave_table::ff_generate_wave_table(
        WAVE_SIN,
        AV_SAMPLE_FMT_DBL,
        &mut table,
        -1,
        -1.0,
        1.0,
        0.0,
    );
}
