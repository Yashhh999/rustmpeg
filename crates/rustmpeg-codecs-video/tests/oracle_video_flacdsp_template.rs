//! Oracle tests for `libavcodec/flacdsp_template.c` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! The 16 decorrelation kernels (4 modes x {16,32}-bit x {packed,planar}) are
//! internal DSP building blocks: the `ffmpeg` / `ffprobe` CLI exposes no
//! surface that calls them directly.  Two differential oracles are used:
//!
//! 1. **gcc C harness (primary, bit-exact).**  A harness `#include`s the
//!    **verbatim** release/9.1 `libavcodec/flacdsp_template.c` four times
//!    (`SAMPLE_SIZE` 16/32 x `PLANAR` 0/1) with only `libavutil/avconfig.h`
//!    stubbed (`AV_HAVE_BIGENDIAN = 0`) and `libavutil/macros.h` verbatim,
//!    built with `gcc -O2 -fwrapv`.  It emits 40 digest cases per function
//!    (channels 1..=8, lengths 0..=127, shifts 0..=31 - the defined range;
//!    out-of-range counts are UB in C and are excluded, see below - and five
//!    input patterns) as an FNV-1a 64 of the sentinel-padded output planes
//!    plus the first/last 8 bytes, and 4 raw hex fixtures per function.  The
//!    transcript is embedded via [`TRANSCRIPT`] and replayed case-for-case
//!    (same LCG, same buffer geometry, same FNV) against the Rust port.
//!
//!    **Shift-count UB:** only the defined range `0..=31` is oracled.
//!    Shifting a 32-bit value by `>= 32` or by a negative count is
//!    undefined in C, and gcc exploits that freedom: at `-O2` it
//!    auto-vectorises to SSE `pslld` (which *zeroes* the result for counts
//!    `> 31`) and constant-propagates the count, so the C output for
//!    out-of-range counts is a compiler artifact that flips with the
//!    optimisation level.  The Rust port's `wrapping_shl` masking (x86
//!    scalar `shl` semantics) is a documented convention, pinned by the
//!    in-module unit tests rather than by the C oracle.
//!
//! 2. **Real ffmpeg 9.1 (bit-exact, end-to-end).**  [`real_ffmpeg_oracle`]
//!    hand-crafts FLAC frames whose subframes are *verbatim* (uncompressed)
//!    samples with a chosen channel-assignment (independent / left-side /
//!    right-side / mid-side), feeds them to the real `ffmpeg` 9.1 FLAC
//!    decoder, and compares the decoded PCM byte-for-byte against the Rust
//!    decorrelation kernels applied to the same verbatim samples.  This
//!    exercises the exact code path `flac_decode_frame` uses
//!    (`s->dsp.decorrelate[ch_mode](frame->data, s->decoded, channels,
//!    blocksize, sample_shift)`), including the `sample_shift = 16 - bps` /
//!    `32 - bps` left-shift and the bps+1 side-channel word width, for
//!    bps 8/16/24/32, packed and planar output.  The streams are *valid*
//!    (the decorrelated values are derived from in-range reconstructed
//!    left/right channels, so the C fallback's truncating stores and the
//!    SIMD kernels' saturating packs agree) and the decode runs with
//!    `-cpuflags 0` to pin the C fallback this port mirrors.
//!
//! # Real ffmpeg / ffprobe discovery
//!
//! [`find_bin`] walks `PATH` for `ffmpeg` / `ffprobe`, skipping any binary
//! whose `-version` output mentions `rustmpeg` (the workspace's own CLI can
//! shadow the system one).  When no usable system binary is found the
//! real-oracle tests print a skip notice and pass.
//!
//! # Regenerating the transcript
//!
//! ```text
//! gcc -O2 -fwrapv -I. -o harness harness.c   # harness.c #includes the
//!                                            # verbatim FFmpeg template
//! ./harness > flacdsp_template_transcript.txt
//! ```
//! The harness source is kept in the session scratch directory; the
//! transcript is committed at `tests/flacdsp_template_transcript.txt`.

//! The harness replay, the FLAC bit-writer and the PCM comparison are a
//! literal mirror of the C oracle (same LCG, same hash, same argument
//! order), so the cast / range-loop lints are inherent here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::needless_raw_string_hashes,
    clippy::redundant_closure,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_map_or,
    clippy::useless_vec
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::flacdsp_template::{
    flac_decorrelate_indep_c_16, flac_decorrelate_indep_c_16p, flac_decorrelate_indep_c_32,
    flac_decorrelate_indep_c_32p, flac_decorrelate_ls_c_16, flac_decorrelate_ls_c_16p,
    flac_decorrelate_ls_c_32, flac_decorrelate_ls_c_32p, flac_decorrelate_ms_c_16,
    flac_decorrelate_ms_c_16p, flac_decorrelate_ms_c_32, flac_decorrelate_ms_c_32p,
    flac_decorrelate_rs_c_16, flac_decorrelate_rs_c_16p, flac_decorrelate_rs_c_32,
    flac_decorrelate_rs_c_32p,
};

/// Output plane size in samples of the digest harness (matches `OUT_SAMPLES`
/// in `harness.c`).  The C harness pads every plane to this size and hashes
/// the padding too, so stray writes past `len` are caught.
const OUT_SAMPLES: usize = 1024;
/// Sentinel tail in bytes appended to every digest output plane (`CANARY`).
const CANARY: usize = 64;

/// Full gcc-harness transcript: 16 functions x (40 digest + 4 raw) = 704
/// lines.  See the module docs.
const TRANSCRIPT: &str = include_str!("flacdsp_template_transcript.txt");

/// A handful of raw fixtures, also present in [`TRANSCRIPT`], embedded
/// directly for transparency.  Each line is
/// `RAW <func> c=<ci> ch=<channels> len=<len> shift=<shift> pat=<pat> in=<hex> out=<hex>`
/// where `in` is the concatenation of the `channels` i32 input planes
/// (little-endian) and `out` the exact output planes (little-endian).
const RAW_FIXTURES: &str = r"RAW flac_decorrelate_indep_c_16 c=0 ch=1 len=1 shift=0 pat=0 in=77274375 out=7727
RAW flac_decorrelate_indep_c_16p c=0 ch=1 len=1 shift=0 pat=0 in=2c467847 out=2c46
RAW flac_decorrelate_indep_c_32 c=0 ch=1 len=1 shift=0 pat=0 in=e150c5d2 out=e150c5d2
RAW flac_decorrelate_indep_c_32p c=0 ch=1 len=1 shift=0 pat=0 in=96089a7a out=96089a7a
RAW flac_decorrelate_ls_c_16 c=0 ch=2 len=1 shift=0 pat=0 in=4b13e7052ed02d7d out=4b131d43
RAW flac_decorrelate_ls_c_16p c=0 ch=2 len=1 shift=0 pat=0 in=00fb5a175fb20f2f out=00fba148
RAW flac_decorrelate_ls_c_32 c=0 ch=2 len=1 shift=0 pat=0 in=b565e675903b55f4 out=b565e675252a9181
RAW flac_decorrelate_ls_c_32p c=0 ch=2 len=1 shift=0 pat=0 in=6a7df9f0c18d6c20 out=6a7df9f0a9ef8cd0
RAW flac_decorrelate_rs_c_16 c=0 ch=2 len=1 shift=0 pat=0 in=4ffbf136623091fb out=b12b6230
RAW flac_decorrelate_rs_c_16p c=0 ch=2 len=1 shift=0 pat=0 in=041305529382a847 out=97959382
RAW flac_decorrelate_rs_c_32 c=0 ch=2 len=1 shift=0 pat=0 in=b9edb23fc4bb4dfa out=7da9003ac4bb4dfa
RAW flac_decorrelate_rs_c_32p c=0 ch=2 len=1 shift=0 pat=0 in=6ed8a48ff5c4c758 out=639d6ce8f5c4c758
RAW flac_decorrelate_ms_c_16 c=0 ch=2 len=1 shift=0 pat=0 in=23f057cc2617ff19 out=b67b9064
RAW flac_decorrelate_ms_c_16p c=0 ch=2 len=1 shift=0 pat=0 in=d89ac6c257e04e61 out=040bad2a
RAW flac_decorrelate_ms_c_32 c=0 ch=2 len=1 shift=0 pat=0 in=8d82da9588c250a8 out=d1e3026a4921b2c1
RAW flac_decorrelate_ms_c_32p c=0 ch=2 len=1 shift=0 pat=0 in=42c11fc5b90f7ec5 out=1fc9dea766b960e2
RAW flac_decorrelate_indep_c_16 c=2 ch=3 len=3 shift=8 pat=2 in=ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f out=00ff00ff00ff00ff00ff00ff00ff00ff00ff
RAW flac_decorrelate_indep_c_16 c=3 ch=4 len=4 shift=31 pat=3 in=00000080000000800000008000000080000000800000008000000080000000800000008000000080000000800000008000000080000000800000008000000080 out=0000000000000000000000000000000000000000000000000000000000000000
RAW flac_decorrelate_ls_c_16p c=2 ch=2 len=3 shift=8 pat=2 in=ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f out=00ff00ff00ff000000000000
RAW flac_decorrelate_ls_c_16p c=3 ch=2 len=4 shift=31 pat=3 in=0000008000000080000000800000008000000080000000800000008000000080 out=00000000000000000000000000000000
RAW flac_decorrelate_rs_c_32 c=2 ch=2 len=3 shift=8 pat=2 in=ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f out=00feffff00ffffff00feffff00ffffff00feffff00ffffff
RAW flac_decorrelate_rs_c_32 c=3 ch=2 len=4 shift=31 pat=3 in=0000008000000080000000800000008000000080000000800000008000000080 out=0000000000000000000000000000000000000000000000000000000000000000
RAW flac_decorrelate_ms_c_32p c=2 ch=2 len=3 shift=8 pat=2 in=ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f out=00ffffff00ffffff00ffffff000000000000000000000000
RAW flac_decorrelate_ms_c_32p c=3 ch=2 len=4 shift=31 pat=3 in=0000008000000080000000800000008000000080000000800000008000000080 out=0000000000000000000000000000000000000000000000000000000000000000";

// ---------------------------------------------------------------------------
// Function table (must match harness.c's FUNCS[] order: fi 0..=15).
// ---------------------------------------------------------------------------

/// `(name, fi, wide, planar, mode)` in the C harness's order.
const FUNCS: [(&str, usize, bool, bool, usize); 16] = [
    ("flac_decorrelate_indep_c_16", 0, false, false, 0),
    ("flac_decorrelate_indep_c_16p", 1, false, true, 0),
    ("flac_decorrelate_indep_c_32", 2, true, false, 0),
    ("flac_decorrelate_indep_c_32p", 3, true, true, 0),
    ("flac_decorrelate_ls_c_16", 4, false, false, 1),
    ("flac_decorrelate_ls_c_16p", 5, false, true, 1),
    ("flac_decorrelate_ls_c_32", 6, true, false, 1),
    ("flac_decorrelate_ls_c_32p", 7, true, true, 1),
    ("flac_decorrelate_rs_c_16", 8, false, false, 2),
    ("flac_decorrelate_rs_c_16p", 9, false, true, 2),
    ("flac_decorrelate_rs_c_32", 10, true, false, 2),
    ("flac_decorrelate_rs_c_32p", 11, true, true, 2),
    ("flac_decorrelate_ms_c_16", 12, false, false, 3),
    ("flac_decorrelate_ms_c_16p", 13, false, true, 3),
    ("flac_decorrelate_ms_c_32", 14, true, false, 3),
    ("flac_decorrelate_ms_c_32p", 15, true, true, 3),
];

fn lookup(name: &str) -> (usize, bool, bool, usize) {
    for &(n, fi, wide, planar, mode) in &FUNCS {
        if n == name {
            return (fi, wide, planar, mode);
        }
    }
    panic!("unknown function {name}");
}

// ---------------------------------------------------------------------------
// Helpers shared with the C harness.
// ---------------------------------------------------------------------------

/// The harness LCG (`lcg()` in `harness.c`).
fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// FNV-1a 64 (`fnv1a_update` in `harness.c`).
fn fnv1a_update(mut h: u64, p: &[u8]) -> u64 {
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn parse_hex8(s: &str) -> [u8; 8] {
    let b = unhex(s);
    let mut out = [0u8; 8];
    out.copy_from_slice(&b);
    out
}

/// Reinterpret a typed plane as little-endian bytes (the C memory layout).
fn plane_bytes<T: Copy>(plane: &[T], le: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    plane.iter().flat_map(|&v| le(v)).collect()
}

// ---------------------------------------------------------------------------
// Digest replay: one line per case, FNV over the sentinel-padded planes.
// ---------------------------------------------------------------------------

macro_rules! replay_digest_typed {
    ($ty:ty, $le:expr, $planar:expr, $indep:path, $ls:path, $rs:path, $ms:path,
     $mode:expr, $channels:expr, $len:expr, $shift:expr, $pat:expr, $seed:expr,
     $want_fnv:expr, $want_b0:expr, $want_last:expr) => {{
        // Input planes, exactly as harness.c's fill_input().
        let mut input: Vec<Vec<i32>> = vec![vec![0i32; $len]; $channels];
        let mut st = $seed;
        for c in 0..$channels {
            for j in 0..$len {
                let r = lcg(&mut st);
                input[c][j] = match $pat {
                    0 => r as i32,
                    1 => 0,
                    2 => i32::MAX,
                    3 => i32::MIN,
                    _ => {
                        if (c + j) & 1 == 1 {
                            i32::MAX
                        } else {
                            i32::MIN
                        }
                    }
                };
            }
        }
        // Output planes: OUT_SAMPLES words + CANARY sentinel words, filled
        // with 0xA5.. exactly like harness.c's memset(out_buf, 0xA5, ...).
        let canary_words = CANARY / std::mem::size_of::<$ty>();
        let plane_words = OUT_SAMPLES + canary_words;
        let nplanes = if $planar { $channels } else { 1 };
        let sentinel: $ty = <$ty>::from_le_bytes([0xA5; std::mem::size_of::<$ty>()]);
        let mut out: Vec<Vec<$ty>> = vec![vec![sentinel; plane_words]; nplanes];
        {
            let mut refs: Vec<&mut [$ty]> =
                out.iter_mut().map(|p| &mut p[..OUT_SAMPLES]).collect();
            let iref: Vec<&[i32]> = input.iter().map(Vec::as_slice).collect();
            match $mode {
                0 => $indep(&mut refs, &iref, $channels as i32, $len as i32, $shift),
                1 => $ls(&mut refs, &iref, $channels as i32, $len as i32, $shift),
                2 => $rs(&mut refs, &iref, $channels as i32, $len as i32, $shift),
                _ => $ms(&mut refs, &iref, $channels as i32, $len as i32, $shift),
            }
        }
        // Per-row FNV (rows are PLANE_MAX apart in C; only row_bytes hashed).
        let mut h: u64 = 1_469_598_103_934_665_603;
        let mut first = [0u8; 8];
        let mut last = [0u8; 8];
        for (pi, plane) in out.iter().enumerate() {
            let bytes = plane_bytes(plane, $le);
            h = fnv1a_update(h, &bytes);
            if pi == 0 {
                first.copy_from_slice(&bytes[..8]);
            }
            last.copy_from_slice(&bytes[bytes.len() - 8..]);
        }
        assert_eq!(h, $want_fnv, "fnv mismatch");
        assert_eq!(first, $want_b0, "b0 mismatch");
        assert_eq!(last, $want_last, "last mismatch");
    }};
}

fn replay_digest(
    name: &str,
    ci: u32,
    channels: usize,
    len: usize,
    shift: i32,
    pat: u32,
    want_fnv: u64,
    want_b0: [u8; 8],
    want_last: [u8; 8],
) {
    let (fi, wide, planar, mode) = lookup(name);
    let seed = 0x9E37_79B9u32
        ^ (fi as u32).wrapping_mul(0x85EB_CA6B)
        ^ ci.wrapping_mul(0xC2B2_AE35);
    match (wide, planar) {
        (false, false) => replay_digest_typed!(
            i16, |v: i16| v.to_le_bytes().to_vec(), false,
            flac_decorrelate_indep_c_16, flac_decorrelate_ls_c_16,
            flac_decorrelate_rs_c_16, flac_decorrelate_ms_c_16,
            mode, channels, len, shift, pat, seed, want_fnv, want_b0, want_last
        ),
        (false, true) => replay_digest_typed!(
            i16, |v: i16| v.to_le_bytes().to_vec(), true,
            flac_decorrelate_indep_c_16p, flac_decorrelate_ls_c_16p,
            flac_decorrelate_rs_c_16p, flac_decorrelate_ms_c_16p,
            mode, channels, len, shift, pat, seed, want_fnv, want_b0, want_last
        ),
        (true, false) => replay_digest_typed!(
            i32, |v: i32| v.to_le_bytes().to_vec(), false,
            flac_decorrelate_indep_c_32, flac_decorrelate_ls_c_32,
            flac_decorrelate_rs_c_32, flac_decorrelate_ms_c_32,
            mode, channels, len, shift, pat, seed, want_fnv, want_b0, want_last
        ),
        (true, true) => replay_digest_typed!(
            i32, |v: i32| v.to_le_bytes().to_vec(), true,
            flac_decorrelate_indep_c_32p, flac_decorrelate_ls_c_32p,
            flac_decorrelate_rs_c_32p, flac_decorrelate_ms_c_32p,
            mode, channels, len, shift, pat, seed, want_fnv, want_b0, want_last
        ),
    }
}

// ---------------------------------------------------------------------------
// Raw fixture replay: exact-size buffers, full input/output hex.
// ---------------------------------------------------------------------------

macro_rules! replay_raw_typed {
    ($ty:ty, $planar:expr, $indep:path, $ls:path, $rs:path, $ms:path,
     $mode:expr, $channels:expr, $len:expr, $shift:expr, $input:expr, $want:expr) => {{
        let nplanes = if $planar { $channels } else { 1 };
        let plane_len = if $planar { $len } else { $len * $channels };
        let mut out: Vec<Vec<$ty>> = vec![vec![0; plane_len]; nplanes];
        {
            let mut refs: Vec<&mut [$ty]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let iref: Vec<&[i32]> = $input.iter().map(Vec::as_slice).collect();
            match $mode {
                0 => $indep(&mut refs, &iref, $channels as i32, $len as i32, $shift),
                1 => $ls(&mut refs, &iref, $channels as i32, $len as i32, $shift),
                2 => $rs(&mut refs, &iref, $channels as i32, $len as i32, $shift),
                _ => $ms(&mut refs, &iref, $channels as i32, $len as i32, $shift),
            }
        }
        let got: Vec<u8> = out
            .iter()
            .flat_map(|plane| {
                plane
                    .iter()
                    .flat_map(|&v| v.to_le_bytes().to_vec())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(got, $want, "raw output mismatch");
    }};
}

fn replay_raw(
    name: &str,
    channels: usize,
    len: usize,
    shift: i32,
    in_hex: &str,
    out_hex: &str,
) {
    let in_bytes = unhex(in_hex);
    let want = unhex(out_hex);
    assert_eq!(in_bytes.len(), channels * len * 4, "raw input size");
    let mut input: Vec<Vec<i32>> = vec![vec![0; len]; channels];
    for c in 0..channels {
        for j in 0..len {
            let off = (c * len + j) * 4;
            input[c][j] = i32::from_le_bytes([
                in_bytes[off],
                in_bytes[off + 1],
                in_bytes[off + 2],
                in_bytes[off + 3],
            ]);
        }
    }
    let (_, wide, planar, mode) = lookup(name);
    match (wide, planar) {
        (false, false) => replay_raw_typed!(
            i16, false,
            flac_decorrelate_indep_c_16, flac_decorrelate_ls_c_16,
            flac_decorrelate_rs_c_16, flac_decorrelate_ms_c_16,
            mode, channels, len, shift, input, want
        ),
        (false, true) => replay_raw_typed!(
            i16, true,
            flac_decorrelate_indep_c_16p, flac_decorrelate_ls_c_16p,
            flac_decorrelate_rs_c_16p, flac_decorrelate_ms_c_16p,
            mode, channels, len, shift, input, want
        ),
        (true, false) => replay_raw_typed!(
            i32, false,
            flac_decorrelate_indep_c_32, flac_decorrelate_ls_c_32,
            flac_decorrelate_rs_c_32, flac_decorrelate_ms_c_32,
            mode, channels, len, shift, input, want
        ),
        (true, true) => replay_raw_typed!(
            i32, true,
            flac_decorrelate_indep_c_32p, flac_decorrelate_ls_c_32p,
            flac_decorrelate_rs_c_32p, flac_decorrelate_ms_c_32p,
            mode, channels, len, shift, input, want
        ),
    }
}

// ---------------------------------------------------------------------------
// Tests: C harness transcript.
// ---------------------------------------------------------------------------

/// Replay all 640 digest cases from the gcc harness transcript.
#[test]
fn c_harness_digest_transcript() {
    let mut n = 0usize;
    for line in TRANSCRIPT.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("RAW ") {
            continue;
        }
        // <func> c=<ci> ch=<ch> len=<len> shift=<shift> pat=<pat> fnv=<hex> b0=<hex> last=<hex>
        let mut it = line.split_whitespace();
        let name = it.next().unwrap();
        let mut kv = |key: &str| -> String {
            let p = it.find(|t| t.starts_with(&format!("{key}="))).unwrap();
            p.split('=').nth(1).unwrap().to_string()
        };
        let ci: u32 = kv("c").parse().unwrap();
        let ch: usize = kv("ch").parse().unwrap();
        let len: usize = kv("len").parse().unwrap();
        let shift: i32 = kv("shift").parse().unwrap();
        let pat: u32 = kv("pat").parse().unwrap();
        let fnv = u64::from_str_radix(&kv("fnv"), 16).unwrap();
        let b0 = parse_hex8(&kv("b0"));
        let last = parse_hex8(&kv("last"));
        replay_digest(name, ci, ch, len, shift, pat, fnv, b0, last);
        n += 1;
    }
    assert_eq!(n, 16 * 40, "digest case count");
}

/// Replay all 64 raw fixtures from the gcc harness transcript.
#[test]
fn c_harness_raw_transcript() {
    let mut n = 0usize;
    for line in TRANSCRIPT.lines() {
        let line = line.trim();
        if !line.starts_with("RAW ") {
            continue;
        }
        let mut it = line.split_whitespace();
        let _raw = it.next().unwrap();
        let name = it.next().unwrap();
        let mut kv = |key: &str| -> String {
            let p = it.find(|t| t.starts_with(&format!("{key}="))).unwrap();
            p.split('=').nth(1).unwrap().to_string()
        };
        let ch: usize = kv("ch").parse().unwrap();
        let len: usize = kv("len").parse().unwrap();
        let shift: i32 = kv("shift").parse().unwrap();
        let in_hex = kv("in");
        let out_hex = kv("out");
        replay_raw(name, ch, len, shift, &in_hex, &out_hex);
        n += 1;
    }
    assert_eq!(n, 16 * 4, "raw case count");
}

/// The hand-picked fixtures embedded directly in this file.
#[test]
fn embedded_raw_fixtures() {
    let mut n = 0usize;
    for line in RAW_FIXTURES.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let _raw = it.next().unwrap();
        let name = it.next().unwrap();
        let mut kv = |key: &str| -> String {
            let p = it.find(|t| t.starts_with(&format!("{key}="))).unwrap();
            p.split('=').nth(1).unwrap().to_string()
        };
        let ch: usize = kv("ch").parse().unwrap();
        let len: usize = kv("len").parse().unwrap();
        let shift: i32 = kv("shift").parse().unwrap();
        let in_hex = kv("in");
        let out_hex = kv("out");
        replay_raw(name, ch, len, shift, &in_hex, &out_hex);
        n += 1;
    }
    assert!(n >= 10, "embedded fixture count {n}");
}

// ---------------------------------------------------------------------------
// Real ffmpeg / ffprobe discovery.
// ---------------------------------------------------------------------------

/// Walk `PATH` for `name` (with `PATHEXT`), skipping any binary whose
/// `-version` mentions `rustmpeg` (the workspace's own CLI).
fn find_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exts: Vec<String> = std::env::var_os("PATHEXT").map_or_else(
        || vec![".EXE".to_string()],
        |p| {
            p.to_string_lossy()
                .split(';')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        },
    );
    for dir in std::env::split_paths(&path) {
        let mut cands = vec![dir.join(name)];
        for e in &exts {
            cands.push(dir.join(format!("{name}{e}")));
        }
        for cand in cands {
            if !cand.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            let ver = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if !ver.contains("rustmpeg") {
                return Some(cand);
            }
        }
    }
    None
}

fn bin_version(bin: &Path) -> String {
    Command::new(bin)
        .arg("-version")
        .output()
        .map_or_default(|o| String::from_utf8_lossy(&o.stdout).to_string())
}

/// Environment oracle: a real ffmpeg/ffprobe 9.1 must be discoverable and
/// must know the `flac` decoder/encoder.  Skips (passes) when absent.
#[test]
fn system_oracle() {
    let Some(ffmpeg) = find_bin("ffmpeg") else {
        eprintln!("system_oracle: no ffmpeg on PATH, skipping");
        return;
    };
    let ver = bin_version(&ffmpeg);
    let first = ver.lines().next().unwrap_or("");
    eprintln!("system_oracle: {first}");
    assert!(
        first.contains("9.1"),
        "expected ffmpeg 9.1, got: {first}"
    );
    let dec = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .map_or_default(|o| String::from_utf8_lossy(&o.stdout).to_string());
    assert!(dec.contains(" flac "), "flac decoder missing:\n{dec}");
    let enc = Command::new(&ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map_or_default(|o| String::from_utf8_lossy(&o.stdout).to_string());
    assert!(enc.contains(" flac "), "flac encoder missing:\n{enc}");
    if let Some(ffprobe) = find_bin("ffprobe") {
        let pv = bin_version(&ffprobe);
        eprintln!("system_oracle: ffprobe {}", pv.lines().next().unwrap_or(""));
        assert!(pv.contains("9.1"), "ffprobe not 9.1: {pv}");
    }
}

// ---------------------------------------------------------------------------
// Real ffmpeg 9.1 bit-exact oracle: hand-crafted verbatim FLAC frames.
// ---------------------------------------------------------------------------

/// MSB-first bit writer (FLAC bit order).
struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    nbits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            nbits: 0,
        }
    }
    fn put(&mut self, val: u64, n: u32) {
        for i in (0..n).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.nbits += 1;
            if self.nbits == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.nbits = 0;
            }
        }
    }
    /// Write `val` as a signed two's-complement `bits`-bit field.
    fn put_signed(&mut self, val: i64, bits: u32) {
        let mask = (1u64 << bits) - 1;
        self.put((val as u64) & mask, bits);
    }
    fn align(&mut self) {
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.buf.push(self.cur);
            self.cur = 0;
            self.nbits = 0;
        }
    }
    fn bytes(&mut self) -> Vec<u8> {
        self.align();
        std::mem::take(&mut self.buf)
    }
}

/// FLAC frame-header CRC-8 (poly 0x07, init 0, MSB-first).
fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// FLAC frame CRC-16 (poly 0x8005, init 0, MSB-first).
fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// channel-assignment codes: 1 = stereo independent, 8 = left-side,
/// 9 = right-side, 10 = mid-side.
fn ch_code(mode: usize) -> u64 {
    match mode {
        0 => 1,
        1 => 8,
        2 => 9,
        _ => 10,
    }
}

/// sample-size codes: 1 = 8, 4 = 16, 6 = 24, 7 = 32.
fn bps_code(bps: i32) -> u64 {
    match bps {
        8 => 1,
        16 => 4,
        24 => 6,
        32 => 7,
        _ => panic!("unsupported bps {bps}"),
    }
}

/// Craft a single-frame FLAC file.  `v0`/`v1` are the *decorrelated*
/// (verbatim subframe) sample values; the side channel (mode 1/2/3) is
/// written with bps+1 bits.  `blocksize` samples per channel.
fn craft_flac(bps: i32, mode: usize, blocksize: usize, v0: &[i32], v1: &[i32]) -> Vec<u8> {
    let channels = 2usize;
    // ---- frame header ----
    let mut bw = BitWriter::new();
    bw.put(0x3FFE, 14); // sync
    bw.put(0, 1); // reserved
    bw.put(0, 1); // blocking strategy: fixed (frame number)
    bw.put(7, 4); // blocksize code 7: 16-bit blocksize-1 follows
    bw.put(9, 4); // sample rate 44100
    bw.put(ch_code(mode), 4);
    bw.put(bps_code(bps), 3);
    bw.put(0, 1); // reserved
    bw.put(0, 8); // UTF-8 frame number 0
    bw.put((blocksize as u64) - 1, 16); // blocksize-1
    let hdr = bw.bytes();
    assert_eq!(hdr.len(), 7);

    // ---- subframes (verbatim) ----
    let mut sw = BitWriter::new();
    for c in 0..channels {
        sw.put(0, 1); // subframe padding (must be 0)
        sw.put(1, 6); // type 1 = verbatim
        sw.put(0, 1); // wasted-bits flag: 0 = no wasted bits
        let vals = if c == 0 { v0 } else { v1 };
        // side channel (ch 1 for left/mid-side, ch 0 for right-side) is bps+1
        let side = match mode {
            1 | 3 => c == 1,
            2 => c == 0,
            _ => false,
        };
        let bits = bps as u32 + u32::from(side);
        for &v in vals {
            sw.put_signed(i64::from(v), bits);
        }
    }
    let sub = sw.bytes();

    // ---- assemble frame ----
    let mut frame = Vec::new();
    frame.extend_from_slice(&hdr);
    frame.push(crc8(&hdr));
    frame.extend_from_slice(&sub);
    let crc = crc16(&frame);
    frame.push((crc >> 8) as u8);
    frame.push((crc & 0xFF) as u8);

    // ---- file: fLaC + STREAMINFO (last metadata block) + frame ----
    let mut file = Vec::new();
    file.extend_from_slice(b"fLaC");
    file.push(0x80); // last metadata block, type 0 (STREAMINFO)
    file.extend_from_slice(&[0, 0, 34]); // 34-byte body
    let mut si = BitWriter::new();
    si.put(blocksize as u64, 16); // min_blocksize
    // FLAC_MIN_BLOCKSIZE = 16: the decoder rejects max_blocksize < 16
    // (ff_flac_parse_streaminfo), so clamp the advertised maximum.
    si.put((blocksize.max(16)) as u64, 16); // max_blocksize
    si.put(0, 24); // min_framesize (unknown)
    si.put(0, 24); // max_framesize (unknown)
    si.put(44100, 20); // sample rate
    si.put((channels as u64) - 1, 3); // channels-1
    si.put((bps as u64) - 1, 5); // bps-1
    si.put(blocksize as u64, 36); // total samples
    let si_bytes = si.bytes();
    assert_eq!(si_bytes.len(), 18);
    file.extend_from_slice(&si_bytes);
    file.extend_from_slice(&[0u8; 16]); // MD5 (not verified by default)
    file.extend_from_slice(&frame);
    file
}

/// Decode `flac` with the real ffmpeg to raw PCM.  `fmt` is the forced
/// decoder output format (`s16`/`s16p`/`s32`/`s32p`); the raw muxer is
/// always the packed little-endian form, so the returned bytes are
/// interleaved samples in both the packed and planar cases.
fn decode_raw(ffmpeg: &Path, flac: &[u8], fmt: &str, raw_path: &Path) -> Vec<u8> {
    let flac_path = raw_path.with_extension("flac");
    std::fs::write(&flac_path, flac).unwrap();
    let raw_fmt = if fmt.starts_with("s16") { "s16le" } else { "s32le" };
    let out = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-cpuflags",
            "0", // force the C fallback (the code this port mirrors)
            "-i",
            flac_path.to_str().unwrap(),
            "-af",
            &format!("aformat=sample_fmts={fmt}"),
            "-f",
            raw_fmt,
            "-y",
            raw_path.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("ffmpeg failed to run: {e}"));
    assert!(
        out.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read(raw_path).unwrap()
}

/// Expected interleaved LE PCM: apply the Rust decorrelation kernels to
/// `v0`/`v1` with `shift`, then interleave to the packed layout.
fn expected_pcm(
    bps: i32,
    mode: usize,
    planar: bool,
    v0: &[i32],
    v1: &[i32],
) -> Vec<u8> {
    let blocksize = v0.len();
    let shift = if bps <= 16 { 16 - bps } else { 32 - bps };
    let wide = bps > 16;
    match (wide, planar) {
        (false, false) => {
            let mut out = vec![0i16; blocksize * 2];
            let mut refs: Vec<&mut [i16]> = vec![&mut out];
            let input: Vec<Vec<i32>> = vec![v0.to_vec(), v1.to_vec()];
            let iref: Vec<&[i32]> = input.iter().map(Vec::as_slice).collect();
            match mode {
                0 => flac_decorrelate_indep_c_16(&mut refs, &iref, 2, blocksize as i32, shift),
                1 => flac_decorrelate_ls_c_16(&mut refs, &iref, 2, blocksize as i32, shift),
                2 => flac_decorrelate_rs_c_16(&mut refs, &iref, 2, blocksize as i32, shift),
                _ => flac_decorrelate_ms_c_16(&mut refs, &iref, 2, blocksize as i32, shift),
            }
            out.iter().flat_map(|&v| v.to_le_bytes().to_vec()).collect()
        }
        (false, true) => {
            let mut p0 = vec![0i16; blocksize];
            let mut p1 = vec![0i16; blocksize];
            let mut refs: Vec<&mut [i16]> = vec![&mut p0, &mut p1];
            let input: Vec<Vec<i32>> = vec![v0.to_vec(), v1.to_vec()];
            let iref: Vec<&[i32]> = input.iter().map(Vec::as_slice).collect();
            match mode {
                0 => flac_decorrelate_indep_c_16p(&mut refs, &iref, 2, blocksize as i32, shift),
                1 => flac_decorrelate_ls_c_16p(&mut refs, &iref, 2, blocksize as i32, shift),
                2 => flac_decorrelate_rs_c_16p(&mut refs, &iref, 2, blocksize as i32, shift),
                _ => flac_decorrelate_ms_c_16p(&mut refs, &iref, 2, blocksize as i32, shift),
            }
            let mut out = Vec::with_capacity(blocksize * 4);
            for j in 0..blocksize {
                out.extend_from_slice(&p0[j].to_le_bytes());
                out.extend_from_slice(&p1[j].to_le_bytes());
            }
            out
        }
        (true, false) => {
            let mut out = vec![0i32; blocksize * 2];
            let mut refs: Vec<&mut [i32]> = vec![&mut out];
            let input: Vec<Vec<i32>> = vec![v0.to_vec(), v1.to_vec()];
            let iref: Vec<&[i32]> = input.iter().map(Vec::as_slice).collect();
            match mode {
                0 => flac_decorrelate_indep_c_32(&mut refs, &iref, 2, blocksize as i32, shift),
                1 => flac_decorrelate_ls_c_32(&mut refs, &iref, 2, blocksize as i32, shift),
                2 => flac_decorrelate_rs_c_32(&mut refs, &iref, 2, blocksize as i32, shift),
                _ => flac_decorrelate_ms_c_32(&mut refs, &iref, 2, blocksize as i32, shift),
            }
            out.iter().flat_map(|&v| v.to_le_bytes().to_vec()).collect()
        }
        (true, true) => {
            let mut p0 = vec![0i32; blocksize];
            let mut p1 = vec![0i32; blocksize];
            let mut refs: Vec<&mut [i32]> = vec![&mut p0, &mut p1];
            let input: Vec<Vec<i32>> = vec![v0.to_vec(), v1.to_vec()];
            let iref: Vec<&[i32]> = input.iter().map(Vec::as_slice).collect();
            match mode {
                0 => flac_decorrelate_indep_c_32p(&mut refs, &iref, 2, blocksize as i32, shift),
                1 => flac_decorrelate_ls_c_32p(&mut refs, &iref, 2, blocksize as i32, shift),
                2 => flac_decorrelate_rs_c_32p(&mut refs, &iref, 2, blocksize as i32, shift),
                _ => flac_decorrelate_ms_c_32p(&mut refs, &iref, 2, blocksize as i32, shift),
            }
            let mut out = Vec::with_capacity(blocksize * 8);
            for j in 0..blocksize {
                out.extend_from_slice(&p0[j].to_le_bytes());
                out.extend_from_slice(&p1[j].to_le_bytes());
            }
            out
        }
    }
}

/// Bit-exact comparison against the real ffmpeg 9.1 FLAC decoder for every
/// (bps, mode, packed/planar) combination.  bps 32 only exercises the
/// independent mode: with decorrelation the decoder routes 33-bps side
/// channels through `decorrelate_33bps` + `decorrelate[0]` instead.
#[test]
fn real_ffmpeg_oracle() {
    let Some(ffmpeg) = find_bin("ffmpeg") else {
        eprintln!("real_ffmpeg_oracle: no ffmpeg on PATH, skipping");
        return;
    };
    let ver = bin_version(&ffmpeg);
    let first = ver.lines().next().unwrap_or("");
    if !first.contains("9.1") {
        eprintln!("real_ffmpeg_oracle: ffmpeg is not 9.1 ({first}), skipping");
        return;
    }
    let scratch = std::env::temp_dir().join(format!("rustmpeg_flacdsp_{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let blocksize = 16usize;
    let mut st = 0xDEAD_BEEFu32;
    let mut cases = 0usize;
    for &bps in &[8i32, 16, 24, 32] {
        let modes: &[usize] = if bps == 32 { &[0] } else { &[0, 1, 2, 3] };
        for &mode in modes {
            for &planar in &[false, true] {
                // Craft a *valid* FLAC stream: pick the reconstructed
                // left/right channels in the bps range, then derive the
                // decorrelated (verbatim subframe) values per mode.  With
                // in-range values the C fallback (truncating store) and the
                // SIMD kernels (saturating pack) agree, and `-cpuflags 0`
                // pins the decode to the C fallback this port mirrors.
                let lim = 1i64 << (bps - 1);
                let rnd = |st: &mut u32| -> i32 {
                    let r = lcg(st) as i64;
                    ((r % (2 * lim)) - lim) as i32
                };
                let left: Vec<i32> = (0..blocksize).map(|_| rnd(&mut st)).collect();
                let right: Vec<i32> = (0..blocksize).map(|_| rnd(&mut st)).collect();
                let (v0, v1): (Vec<i32>, Vec<i32>) = match mode {
                    0 => (left.clone(), right.clone()),
                    1 => (
                        left.clone(),
                        left.iter().zip(&right).map(|(l, r)| l - r).collect(),
                    ),
                    2 => (
                        left.iter().zip(&right).map(|(l, r)| l - r).collect(),
                        right.clone(),
                    ),
                    _ => (
                        left.iter().zip(&right).map(|(l, r)| (l + r) >> 1).collect(),
                        left.iter().zip(&right).map(|(l, r)| l - r).collect(),
                    ),
                };
                let flac = craft_flac(bps, mode, blocksize, &v0, &v1);
                let fmt = match (bps, planar) {
                    (_, false) if bps <= 16 => "s16",
                    (_, true) if bps <= 16 => "s16p",
                    (_, false) => "s32",
                    (_, true) => "s32p",
                };
                let raw_path = scratch.join(format!("b{bps}_m{mode}_p{planar}.raw"));
                let got = decode_raw(&ffmpeg, &flac, fmt, &raw_path);
                let want = expected_pcm(bps, mode, planar, &v0, &v1);
                assert_eq!(
                    got.len(),
                    want.len(),
                    "bps={bps} mode={mode} planar={planar}: decoded {} bytes, expected {}",
                    got.len(),
                    want.len()
                );
                assert_eq!(
                    got, want,
                    "bps={bps} mode={mode} planar={planar}: PCM mismatch"
                );
                cases += 1;
            }
        }
    }
    // bps 32: 1 mode x 2 planar = 2; bps 8/16/24: 3 x 4 modes x 2 = 24.
    assert_eq!(cases, 2 + 3 * 4 * 2, "case count");
    eprintln!("real_ffmpeg_oracle: {cases} cases bit-exact vs {first}");
}

/// Two-frame file: exercises the UTF-8 frame-number increment and repeated
/// decorrelation through the real decoder.
#[test]
fn real_ffmpeg_oracle_two_frames() {
    let Some(ffmpeg) = find_bin("ffmpeg") else {
        eprintln!("real_ffmpeg_oracle_two_frames: no ffmpeg, skipping");
        return;
    };
    let ver = bin_version(&ffmpeg);
    if !ver.lines().next().unwrap_or("").contains("9.1") {
        eprintln!("real_ffmpeg_oracle_two_frames: not 9.1, skipping");
        return;
    }
    let scratch = std::env::temp_dir().join(format!("rustmpeg_flacdsp2_{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let blocksize = 8usize;
    // two independent stereo frames, mid-side decorrelation
    let v0 = vec![1i32, -2, 3, -4, 5, -6, 7, -8];
    let v1 = vec![0i32, 1, -1, 2, -2, 3, -3, 4];
    let frame = craft_flac(16, 3, blocksize, &v0, &v1);
    // craft_flac builds a whole file; split off its single frame and
    // concatenate two copies with frame numbers 0 and 1.
    let file = frame;
    // frame begins after "fLaC" (4) + metadata block header (4) + STREAMINFO (34)
    let frame_start = 4 + 4 + 34;
    let one_frame = &file[frame_start..];
    let mut two = Vec::new();
    two.extend_from_slice(&file[..frame_start]);
    two.extend_from_slice(one_frame);
    // second frame: same bytes but UTF-8 frame number 1 (byte 4 of the
    // 7-byte header) and recomputed CRC-8/CRC-16.
    let mut f2 = one_frame.to_vec();
    f2[4] = 1; // frame number 1
    let crc = crc8(&f2[..7]);
    f2[7] = crc;
    let crc16 = crc16(&f2[..f2.len() - 2]);
    let n = f2.len();
    f2[n - 2] = (crc16 >> 8) as u8;
    f2[n - 1] = (crc16 & 0xFF) as u8;
    two.extend_from_slice(&f2);

    let raw_path = scratch.join("two.raw");
    let got = decode_raw(&ffmpeg, &two, "s16p", &raw_path);
    let want = expected_pcm(16, 3, true, &v0, &v1);
    let mut want2 = want.clone();
    want2.extend_from_slice(&want);
    assert_eq!(got, want2, "two-frame PCM mismatch");
}
