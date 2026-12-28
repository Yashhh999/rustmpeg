//! Oracle differential for `rustmpeg_filter::ebur128` (libavfilter/ebur128.c,
//! FFmpeg release/9.1).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/ebur128_oracle.txt` is the verbatim transcript
//! of a C harness that `#include`s the **verbatim** upstream `ebur128.c` (so
//! the file-scope static histogram tables are visible) and links the
//! release/9.1 static `libavutil.a`:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter oracle_ebur128.c \
//!     -L$FF9_INST/lib -lavutil -lm -lpthread -o oracle_ebur128
//! ./oracle_ebur128 > ebur128_oracle.txt
//! ```
//!
//! (`FF9=/home/vscode/ffmpeg9`, `FF9_INST=/home/vscode/ffmpeg9-inst`, both at
//! git `9.1`; the local `libavfilter/ebur128.c` is byte-identical to the
//! GitHub release/9.1 fetch.)  The harness was also built with
//! `-fsanitize=address,undefined` and produced a byte-identical transcript,
//! so no exercised path relies on upstream UB.  Every `ff_ebur128_*` entry
//! point is driven: init/destroy, set_channel (all return-code paths),
//! interleaved add_frames over 25 scenarios (1/2/4/5/6/8 channels, sample
//! rates 8000..96000 incl. odd 12345/44101, windows 0/100/1000/6000, every
//! mode bit, dual-mono, surround-weighted maps, subnormal input, silence,
//! frames==0, chunk boundaries), and all loudness/peak/LRA/relative-threshold
//! queries including the EINVAL and -inf/-70/0.0 edge paths.
//!
//! The scenario-driven generator is not kept; instead
//! `tests/oracle_filter_ebur128/harness.c` is a **replay-verifier** that
//! `#include`s the verbatim `tests/oracle_filter_ebur128/ebur128.c` copy and
//! re-executes every fixture record through the real C code, checking every
//! field (return codes, raw `out` bits, sample-stream FNV-1a hashes, and the
//! `HISTE`/`HISTB` table bits).  Rebuild and re-verify with:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter \
//!     -o /tmp/opencode/ebur128/harness harness.c \
//!     -L$FF9_INST/lib -lavutil -lm -lpthread
//! /tmp/opencode/ebur128/harness ../fixtures/ebur128_oracle.txt \
//!     > /tmp/opencode/ebur128/replayed.txt
//! diff ../fixtures/ebur128_oracle.txt /tmp/opencode/ebur128/replayed.txt
//! ```
//!
//! (run from `tests/oracle_filter_ebur128/`).  Exit status 0 and an empty
//! diff mean the fixture is a byte-for-byte faithful C transcript.
//!
//! # Fixture format
//!
//! Line-oriented; hex is used for every double (raw IEEE-754 bits) and for
//! the sample-stream checksum:
//!
//! ```text
//! VER 9.1
//! HISTE <i> <hex>            histogram_energies[i]        (unit-tested)
//! HISTB <i> <hex>            histogram_energy_boundaries[i] (unit-tested)
//! SC <name>                  scenario start
//! INIT <slot> <ch> <sr> <win> <mode> <ok>
//! SECH <slot> <n> <val> <ret>
//! ADD <slot> <frames> <sig> <p1> <p2> <seed> <hash>
//! GLOBAL|SHORT|LRA|REL <slot> <ret> <hex>
//! PEAK <slot> <ch> <ret> <hex>
//! PEAKX <slot> <ret> <hex>          sample_peak(channels) -> EINVAL
//! LRAM <size> <slot0> ... <slotN-1> <ret> <hex>   (-1 == NULL state)
//! DST <slot>
//! ENDSC
//! ```
//!
//! `ADD` does **not** ship the audio: the harness generates
//! `frames * channels` interleaved samples from the pure signal function
//! `gen_sample(sig, p1, p2, abs_sample_index, seed)` (splitmix64-based,
//! integer-exact, no libm) and records the FNV-1a 64 of the sample bits as
//! `<hash>`.  This test regenerates the identical samples, verifies the hash,
//! and feeds them through the Rust port.  `p1`/`p2` are either raw double bits
//! or integer periods depending on `sig` (see `gen_sample`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop
)]

use rustmpeg_filter::ebur128::{
    ff_ebur128_add_frames_double, ff_ebur128_destroy, ff_ebur128_init,
    ff_ebur128_loudness_global, ff_ebur128_loudness_range,
    ff_ebur128_loudness_range_multiple, ff_ebur128_loudness_shortterm,
    ff_ebur128_relative_threshold, ff_ebur128_sample_peak, ff_ebur128_set_channel,
    FFEBUR128State,
};

/// The C harness's `SENTINEL` (`-1234.5678`): the `out` value is pre-seeded
/// with it so the transcript reveals whether a query wrote the output.
const SENTINEL: f64 = -1234.5678;

const ORACLE: &str = include_str!("fixtures/ebur128_oracle.txt");

// ---------------------------------------------------------------------------
// deterministic signal generation (1:1 with the C harness)
// ---------------------------------------------------------------------------

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// sig: 0 silence, 1 rand[-1,1], 2 dc(p1=bits), 3 alt(p1=bits),
/// 4 impulse(p1=period,p2=bits), 5 sawtooth(p1=period), 6 subnormals,
/// 7 square(p1=period,p2=bits), 8 rand*1e-30.
fn gen_sample(sig: i32, p1: u64, p2: u64, s: u64, seed: u64) -> f64 {
    match sig {
        0 => 0.0,
        1 => {
            let r = splitmix64(seed ^ s.wrapping_mul(0x9e3779b97f4a7c15));
            (r >> 11) as f64 / 9007199254740992.0 * 2.0 - 1.0
        }
        2 => f64::from_bits(p1),
        3 => {
            let v = f64::from_bits(p1);
            if s & 1 != 0 {
                -v
            } else {
                v
            }
        }
        4 => {
            let v = f64::from_bits(p2);
            if s % p1 == 0 {
                v
            } else {
                0.0
            }
        }
        5 => (s % p1) as f64 / p1 as f64 * 2.0 - 1.0,
        6 => {
            let mut b = (s % 2000) + 1;
            if s & 1 != 0 {
                b |= 0x8000_0000_0000_0000;
            }
            f64::from_bits(b)
        }
        7 => {
            let v = f64::from_bits(p2);
            if s % p1 < p1 / 2 {
                v
            } else {
                -v
            }
        }
        8 => {
            let r = splitmix64(seed ^ s.wrapping_mul(0x9e3779b97f4a7c15));
            ((r >> 11) as f64 / 9007199254740992.0 * 2.0 - 1.0) * 1e-30
        }
        _ => 0.0,
    }
}

fn gen_hash(sig: i32, p1: u64, p2: u64, start: u64, n: usize, seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for k in 0..n {
        let v = gen_sample(sig, p1, p2, start + k as u64, seed);
        h ^= v.to_bits();
        h = h.wrapping_mul(0x1000_0000_1b3);
    }
    h
}

// ---------------------------------------------------------------------------
// replay engine
// ---------------------------------------------------------------------------

struct Replayer {
    states: [Option<FFEBUR128State>; 8],
    abs: [u64; 8],
}

impl Replayer {
    fn new() -> Self {
        Self {
            states: std::array::from_fn(|_| None),
            abs: [0; 8],
        }
    }

    fn next<'a>(it: &mut impl Iterator<Item = &'a str>) -> &'a str {
        it.next().unwrap()
    }

    /// Execute one transcript record and return the line the Rust port
    /// produces; the caller requires it to equal the fixture line.
    fn step(&mut self, line: &str) -> String {
        let mut it = line.split(' ');
        let tag = Self::next(&mut it);
        match tag {
            "VER" | "SC" | "ENDSC" => line.to_string(),
            "INIT" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let ch = Self::next(&mut it).parse::<u32>().unwrap();
                let sr = Self::next(&mut it).parse::<u64>().unwrap();
                let win = Self::next(&mut it).parse::<u64>().unwrap();
                let mode = Self::next(&mut it).parse::<i32>().unwrap();
                let st = ff_ebur128_init(ch, sr, win, mode);
                self.states[slot] = st;
                self.abs[slot] = 0;
                format!(
                    "INIT {slot} {ch} {sr} {win} {mode} {}",
                    self.states[slot].is_some() as i32
                )
            }
            "SECH" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let n = Self::next(&mut it).parse::<u32>().unwrap();
                let val = Self::next(&mut it).parse::<i32>().unwrap();
                let ret = ff_ebur128_set_channel(self.states[slot].as_mut().unwrap(), n, val);
                format!("SECH {slot} {n} {val} {ret}")
            }
            "ADD" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let frames = Self::next(&mut it).parse::<usize>().unwrap();
                let sig = Self::next(&mut it).parse::<i32>().unwrap();
                let p1 = u64::from_str_radix(Self::next(&mut it), 10).unwrap();
                let p2 = u64::from_str_radix(Self::next(&mut it), 10).unwrap();
                let seed = u64::from_str_radix(Self::next(&mut it), 10).unwrap();
                let channels = self.states[slot].as_ref().unwrap().channels as usize;
                let n = frames * channels;
                let start = self.abs[slot];
                let hash = gen_hash(sig, p1, p2, start, n, seed);
                let mut buf = vec![0.0f64; n];
                for k in 0..n {
                    buf[k] = gen_sample(sig, p1, p2, start + k as u64, seed);
                }
                ff_ebur128_add_frames_double(self.states[slot].as_mut().unwrap(), &buf, frames);
                self.abs[slot] += n as u64;
                format!("ADD {slot} {frames} {sig} {p1} {p2} {seed} {hash:016x}")
            }
            "GLOBAL" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let mut out = SENTINEL;
                let ret = ff_ebur128_loudness_global(self.states[slot].as_ref().unwrap(), &mut out);
                format!("GLOBAL {slot} {ret} {:016x}", out.to_bits())
            }
            "SHORT" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let mut out = SENTINEL;
                let ret =
                    ff_ebur128_loudness_shortterm(self.states[slot].as_mut().unwrap(), &mut out);
                format!("SHORT {slot} {ret} {:016x}", out.to_bits())
            }
            "LRA" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let mut out = SENTINEL;
                let ret = ff_ebur128_loudness_range(self.states[slot].as_ref().unwrap(), &mut out);
                format!("LRA {slot} {ret} {:016x}", out.to_bits())
            }
            "REL" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let mut out = SENTINEL;
                let ret =
                    ff_ebur128_relative_threshold(self.states[slot].as_ref().unwrap(), &mut out);
                format!("REL {slot} {ret} {:016x}", out.to_bits())
            }
            "PEAK" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let ch = Self::next(&mut it).parse::<u32>().unwrap();
                let mut out = SENTINEL;
                let ret = ff_ebur128_sample_peak(self.states[slot].as_ref().unwrap(), ch, &mut out);
                format!("PEAK {slot} {ch} {ret} {:016x}", out.to_bits())
            }
            "PEAKX" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                let ch = self.states[slot].as_ref().unwrap().channels;
                let mut out = SENTINEL;
                let ret = ff_ebur128_sample_peak(self.states[slot].as_ref().unwrap(), ch, &mut out);
                format!("PEAKX {slot} {ret} {:016x}", out.to_bits())
            }
            "LRAM" => {
                let size = Self::next(&mut it).parse::<usize>().unwrap();
                let mut slots = Vec::with_capacity(size);
                for _ in 0..size {
                    slots.push(Self::next(&mut it).parse::<i32>().unwrap());
                }
                let sts: Vec<Option<&FFEBUR128State>> = slots
                    .iter()
                    .map(|&s| {
                        if s < 0 {
                            None
                        } else {
                            self.states[s as usize].as_ref()
                        }
                    })
                    .collect();
                let mut out = SENTINEL;
                let ret = ff_ebur128_loudness_range_multiple(&sts, &mut out);
                let mut line = format!("LRAM {size}");
                for s in &slots {
                    line.push_str(&format!(" {s}"));
                }
                format!("{line} {ret} {:016x}", out.to_bits())
            }
            "DST" => {
                let slot = Self::next(&mut it).parse::<usize>().unwrap();
                ff_ebur128_destroy(&mut self.states[slot]);
                format!("DST {slot}")
            }
            other => panic!("unknown transcript tag {other:?} in {line:?}"),
        }
    }

    fn replay(&mut self) {
        let expected: Vec<&str> = ORACLE
            .lines()
            .filter(|l| !l.starts_with("HISTE") && !l.starts_with("HISTB"))
            .collect();
        let mut actual: Vec<String> = Vec::with_capacity(expected.len());
        for (idx, line) in expected.iter().enumerate() {
            let got = self.step(line);
            if got != *line {
                panic!(
                    "oracle mismatch at record {idx} (scenario context below):\n  expected: {line}\n  actual:   {got}\n  last records:\n{}",
                    actual.iter().rev().take(6).map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n")
                );
            }
            actual.push(got);
        }
        assert_eq!(actual.len(), expected.len());
    }
}

#[test]
fn ebur128_oracle_replay() {
    let mut r = Replayer::new();
    r.replay();
}
