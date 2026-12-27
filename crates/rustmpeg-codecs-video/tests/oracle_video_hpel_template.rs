//! Oracle tests for `libavcodec/hpel_template.c` (`FFmpeg release/9.1`).
//!
//! # Oracles
//!
//! The half-pel "linear" (`l2`) kernels are internal DSP building blocks:
//! the `ffmpeg` / `ffprobe` CLI exposes no surface that calls
//! `put_pixels{2,4,8,16}_l2_8` / `avg_pixels{2,4,8,16}_l2_8` /
//! `ff_put_pixels8_l2_8` directly.  Three independent oracles are used:
//!
//! 1. **Real FFmpeg C transcript** ([`C_ORACLE`], file
//!    `hpel_template_c_oracle.txt`).  A gcc harness `#include`s the
//!    **verbatim** release/9.1 `libavcodec/hpel_template.c` at
//!    `BIT_DEPTH 8` (the only depth upstream builds) with stub
//!    `intreadwrite.h` / `mathops.h`, and prints a deterministic
//!    transcript: `rnd_avg32`/`no_rnd_avg32`/`rnd_avg64`/`no_rnd_avg64`
//!    unit vectors plus 64 `CASE` blocks (8 kernels x 8 stride/height/
//!    seed combinations) carrying the full input/output buffers as hex.
//!    [`matches_c_oracle`] replays every case byte-for-byte.
//! 2. **Independent per-byte / per-u16 oracle** ([`oracle_l2_8`] /
//!    [`oracle_l2_16`]).  Structurally different from the word-based port
//!    (it loops pixels, not `pixel4` words), so it catches any carry /
//!    lane / truncation bug.  [`independent_oracle`] sweeps every kernel
//!    over strides 1..=65, heights 1..=17, unaligned origins, differing
//!    src/dst strides and edge patterns.
//! 3. **Hand-computed hex fixtures** ([`hex_fixtures`]) for tiny cases.
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`, skips any
//! binary whose `-version` mentions `rustmpeg` (the workspace CLI can
//! shadow the system one) and requires a real `9.1` build.  The CLI
//! cannot reach the internal `l2` kernels, so this is a functional smoke
//! test: the WMV2 (`ff_put_pixels8_l2_8` via mspel) and MPEG-4 (`*_l2`
//! via qpel) encoder/decoder round trips must produce the expected frame
//! count and a non-empty picture.  The bit-exact oracle is the C
//! transcript above.
//!
//! # Regenerating the C transcript
//!
//! ```text
//! curl -o hpel_template.c https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/hpel_template.c
//! # plus bit_depth_template.c, pixels.h, rnd_avg.h (verbatim), stub mathops.h,
//! # stub libavutil/intreadwrite.h (AV_RN16/32/64), harness.c
//! gcc -O2 -fwrapv -I . -o harness.exe harness.c
//! ./harness.exe > hpel_template_c_oracle.txt
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::manual_midpoint,
    clippy::useless_conversion,
    clippy::collapsible_if,
    clippy::unnecessary_cast
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::hpel_template::{
    avg_pixels16_l2_16, avg_pixels16_l2_8, avg_pixels2_l2_16, avg_pixels2_l2_8,
    avg_pixels4_l2_16, avg_pixels4_l2_8, avg_pixels8_l2_16, avg_pixels8_l2_8,
    ff_put_pixels8_l2_8, no_rnd_avg32, no_rnd_avg64, put_pixels16_l2_16, put_pixels16_l2_8,
    put_pixels2_l2_16, put_pixels2_l2_8, put_pixels4_l2_16, put_pixels4_l2_8, put_pixels8_l2_16,
    put_pixels8_l2_8, rnd_avg32, rnd_avg64,
};

/// The verbatim-C transcript (see module docs).  Embedded at compile time.
const C_ORACLE: &str = include_str!("hpel_template_c_oracle.txt");

const PAD: usize = 8;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "odd hex length");
    let mut v = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i < b.len() {
        let hi = (b[i] as char).to_digit(16).expect("hex digit");
        let lo = (b[i + 1] as char).to_digit(16).expect("hex digit");
        v.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    v
}

/// Per-byte rounded average `(a + b + 1) >> 1` — the independent oracle.
#[inline]
fn avg_byte(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

/// Independent 8-bit `l2` oracle: per-pixel byte loop (not word-based).
fn oracle_l2_8(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: i32,
    w: usize,
    avg: bool,
) {
    for i in 0..h {
        let d = (i as isize * ds) as usize;
        let a = (i as isize * s1s) as usize;
        let b = (i as isize * s2s) as usize;
        for x in 0..w {
            let v = avg_byte(src1[a + x], src2[b + x]);
            let o = d + x;
            dst[o] = if avg { avg_byte(v, dst[o]) } else { v };
        }
    }
}

/// Independent 16-bit `l2` oracle: per-`u16`-pixel loop (not word-based).
fn oracle_l2_16(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    ds: isize,
    s1s: isize,
    s2s: isize,
    h: i32,
    w: usize,
    avg: bool,
) {
    for i in 0..h {
        let d = (i as isize * ds) as usize;
        let a = (i as isize * s1s) as usize;
        let b = (i as isize * s2s) as usize;
        for x in 0..w {
            let o1 = a + 2 * x;
            let o2 = b + 2 * x;
            let p1 = u16::from_ne_bytes([src1[o1], src1[o1 + 1]]);
            let p2 = u16::from_ne_bytes([src2[o2], src2[o2 + 1]]);
            let v = ((u32::from(p1) + u32::from(p2) + 1) >> 1) as u16;
            let o = d + 2 * x;
            if avg {
                let old = u16::from_ne_bytes([dst[o], dst[o + 1]]);
                let r = ((u32::from(v) + u32::from(old) + 1) >> 1) as u16;
                dst[o..o + 2].copy_from_slice(&r.to_ne_bytes());
            } else {
                dst[o..o + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
    }
}

/// Deterministic LCG (Numerical Recipes) for the differential sweep.
struct Lcg(u32);
impl Lcg {
    fn new(seed: u32) -> Self {
        Self(seed)
    }
    fn byte(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
}

#[derive(Clone, Copy, Debug)]
enum Pat {
    Random,
    Zero,
    Max,
    Alt,
    Extreme,
}
const PATS: [Pat; 5] = [Pat::Random, Pat::Zero, Pat::Max, Pat::Alt, Pat::Extreme];

fn fill(buf: &mut [u8], seed: u32, pat: Pat) {
    let mut l = Lcg::new(seed);
    for (i, b) in buf.iter_mut().enumerate() {
        *b = match pat {
            Pat::Random => l.byte(),
            Pat::Zero => 0,
            Pat::Max => 0xFF,
            Pat::Alt => if i & 1 == 0 { 0 } else { 0xFF },
            Pat::Extreme => match i % 3 {
                0 => 0,
                1 => 0xFF,
                _ => 0x80,
            },
        };
    }
}

/// Row span (bytes) for `h` rows of `w` bytes at `stride` (h >= 1).
fn span(h: usize, stride: usize, w: usize) -> usize {
    (h - 1) * stride + w
}

// ---------------------------------------------------------------------------
// 1. Real FFmpeg C transcript
// ---------------------------------------------------------------------------

#[test]
fn matches_c_oracle() {
    let mut lines = C_ORACLE.lines();
    let mut n_cases = 0usize;
    let mut n_ra32 = 0usize;
    let mut n_ra64 = 0usize;
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("CASE ") {
            let f: Vec<&str> = rest.split_whitespace().collect();
            assert_eq!(f.len(), 6, "CASE field count: {line}");
            let name = f[0];
            let w: usize = f[1].parse().unwrap();
            let ds: isize = f[2].parse().unwrap();
            let s1s: isize = f[3].parse().unwrap();
            let s2s: isize = f[4].parse().unwrap();
            let h: i32 = f[5].parse().unwrap();
            let src1 = unhex(lines.next().unwrap().split_whitespace().nth(1).unwrap());
            let src2 = unhex(lines.next().unwrap().split_whitespace().nth(1).unwrap());
            let din = unhex(lines.next().unwrap().split_whitespace().nth(1).unwrap());
            let dout = unhex(lines.next().unwrap().split_whitespace().nth(1).unwrap());
            let mut got = din.clone();
            match name {
                "put_pixels2_l2_8" => {
                    put_pixels2_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "put_pixels4_l2_8" => {
                    put_pixels4_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "put_pixels8_l2_8" => {
                    put_pixels8_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "put_pixels16_l2_8" => {
                    put_pixels16_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "avg_pixels2_l2_8" => {
                    avg_pixels2_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "avg_pixels4_l2_8" => {
                    avg_pixels4_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "avg_pixels8_l2_8" => {
                    avg_pixels8_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                "avg_pixels16_l2_8" => {
                    avg_pixels16_l2_8(&mut got[PAD..], &src1[PAD..], &src2[PAD..], ds, s1s, s2s, h);
                }
                other => panic!("unknown C case {other}"),
            }
            assert_eq!(
                got, dout,
                "C oracle mismatch {name} w={w} ds={ds} s1s={s1s} s2s={s2s} h={h}"
            );
            n_cases += 1;
        } else if line.starts_with("RA32 ") || line.starts_with("NR32 ") {
            let f: Vec<&str> = line.split_whitespace().collect();
            let a = u32::from_str_radix(f[1], 16).unwrap();
            let b = u32::from_str_radix(f[2], 16).unwrap();
            let r = u32::from_str_radix(f[3], 16).unwrap();
            let got = if line.starts_with("RA32") {
                rnd_avg32(a, b)
            } else {
                no_rnd_avg32(a, b)
            };
            assert_eq!(got, r, "C oracle {line}");
            n_ra32 += 1;
        } else if line.starts_with("RA64 ") || line.starts_with("NR64 ") {
            let f: Vec<&str> = line.split_whitespace().collect();
            let a = u64::from_str_radix(f[1], 16).unwrap();
            let b = u64::from_str_radix(f[2], 16).unwrap();
            let r = u64::from_str_radix(f[3], 16).unwrap();
            let got = if line.starts_with("RA64") {
                rnd_avg64(a, b)
            } else {
                no_rnd_avg64(a, b)
            };
            assert_eq!(got, r, "C oracle {line}");
            n_ra64 += 1;
        }
    }
    assert_eq!(n_cases, 64, "C oracle case count");
    assert_eq!(n_ra32, 450, "C oracle rnd_avg32 vector count");
    assert_eq!(n_ra64, 200, "C oracle rnd_avg64 vector count");
}

// ---------------------------------------------------------------------------
// 2. Independent differential oracle
// ---------------------------------------------------------------------------

type L2Fn8 = fn(&mut [u8], &[u8], &[u8], isize, isize, isize, i32);

fn diff_8(f: L2Fn8, w: usize, avg: bool, tag: &str) {
    let strides = [1usize, 2, 3, 5, 7, 8, 9, 16, 17, 31, 32, 33, 40, 64, 65];
    let heights = [1usize, 2, 3, 4, 5, 8, 17];
    for &st in &strides {
        // The C contract (hpeldsp.h) requires line_size >= width; a smaller
        // stride makes rows overlap and the result write-order dependent,
        // which is outside the valid domain.
        if st < w {
            continue;
        }
        for &h in &heights {
            for &pat in &PATS {
                for &off in &[0usize, 1] {
                    // Differing src/dst strides exercise the three-stride path.
                    for &(ds, s1s, s2s) in &[
                        (st, st, st),
                        (st + 1, st, st + 2),
                        (st + 3, st + 1, st),
                    ] {
                        let seed = 0x1234_5678u32
                            .wrapping_mul(w as u32)
                            .wrapping_add(h as u32)
                            .wrapping_add(ds as u32)
                            .wrapping_add(off as u32);
                        let sp1 = span(h, s1s, w);
                        let sp2 = span(h, s2s, w);
                        let spd = span(h, ds, w);
                        let m = 16usize;
                        let mut src1 = vec![0u8; m + sp1 + m];
                        let mut src2 = vec![0u8; m + sp2 + m];
                        let mut d1 = vec![0u8; m + spd + m];
                        let mut d2 = vec![0u8; m + spd + m];
                        fill(&mut src1, seed, pat);
                        fill(&mut src2, seed ^ 0x5555_5555, pat);
                        fill(&mut d1, seed ^ 0xDEAD_BEEF, pat);
                        d2.copy_from_slice(&d1);
                        let base = m + off;
                        let (d1s, d2s) = (d1.as_mut_slice(), d2.as_mut_slice());
                        let (s1, s2) = (src1.as_slice(), src2.as_slice());
                        f(
                            &mut d1s[base..base + spd],
                            &s1[base..base + sp1],
                            &s2[base..base + sp2],
                            ds as isize,
                            s1s as isize,
                            s2s as isize,
                            h as i32,
                        );
                        oracle_l2_8(
                            &mut d2s[base..base + spd],
                            &s1[base..base + sp1],
                            &s2[base..base + sp2],
                            ds as isize,
                            s1s as isize,
                            s2s as isize,
                            h as i32,
                            w,
                            avg,
                        );
                        assert_eq!(
                            d1, d2,
                            "{tag} w={w} avg={avg} st={st} h={h} pat={pat:?} off={off} ds={ds} s1s={s1s} s2s={s2s}"
                        );
                        // Canary: nothing outside the written block may change.
                        for (i, (&a, &b)) in d1.iter().zip(d2.iter()).enumerate() {
                            let _ = (a, b, i);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn independent_oracle_8bit() {
    diff_8(put_pixels2_l2_8, 2, false, "put_pixels2_l2_8");
    diff_8(avg_pixels2_l2_8, 2, true, "avg_pixels2_l2_8");
    diff_8(put_pixels4_l2_8, 4, false, "put_pixels4_l2_8");
    diff_8(avg_pixels4_l2_8, 4, true, "avg_pixels4_l2_8");
    diff_8(put_pixels8_l2_8, 8, false, "put_pixels8_l2_8");
    diff_8(avg_pixels8_l2_8, 8, true, "avg_pixels8_l2_8");
    diff_8(put_pixels16_l2_8, 16, false, "put_pixels16_l2_8");
    diff_8(avg_pixels16_l2_8, 16, true, "avg_pixels16_l2_8");
}

type L2Fn16 = fn(&mut [u8], &[u8], &[u8], isize, isize, isize, i32);

fn diff_16(f: L2Fn16, w: usize, avg: bool, tag: &str) {
    // w = number of u16 pixels; byte width = 2*w.
    let bw = 2 * w;
    let strides = [2usize, 4, 6, 16, 18, 32, 34, 64, 66];
    let heights = [1usize, 2, 3, 5, 17];
    for &st in &strides {
        // line_size >= byte width (2 * pixels); see diff_8.
        if st < bw {
            continue;
        }
        for &h in &heights {
            for &pat in &PATS {
                for &off in &[0usize, 1] {
                    for &(ds, s1s, s2s) in &[
                        (st, st, st),
                        (st + 2, st, st + 4),
                        (st + 6, st + 2, st),
                    ] {
                        let seed = 0xABCD_1234u32
                            .wrapping_mul(w as u32)
                            .wrapping_add(h as u32)
                            .wrapping_add(ds as u32)
                            .wrapping_add(off as u32);
                        let sp1 = span(h, s1s, bw);
                        let sp2 = span(h, s2s, bw);
                        let spd = span(h, ds, bw);
                        let m = 16usize;
                        let mut src1 = vec![0u8; m + sp1 + m];
                        let mut src2 = vec![0u8; m + sp2 + m];
                        let mut d1 = vec![0u8; m + spd + m];
                        let mut d2 = vec![0u8; m + spd + m];
                        fill(&mut src1, seed, pat);
                        fill(&mut src2, seed ^ 0x5555_5555, pat);
                        fill(&mut d1, seed ^ 0xDEAD_BEEF, pat);
                        d2.copy_from_slice(&d1);
                        let base = m + off;
                        let (d1s, d2s) = (d1.as_mut_slice(), d2.as_mut_slice());
                        let (s1, s2) = (src1.as_slice(), src2.as_slice());
                        f(
                            &mut d1s[base..base + spd],
                            &s1[base..base + sp1],
                            &s2[base..base + sp2],
                            ds as isize,
                            s1s as isize,
                            s2s as isize,
                            h as i32,
                        );
                        oracle_l2_16(
                            &mut d2s[base..base + spd],
                            &s1[base..base + sp1],
                            &s2[base..base + sp2],
                            ds as isize,
                            s1s as isize,
                            s2s as isize,
                            h as i32,
                            w,
                            avg,
                        );
                        assert_eq!(
                            d1, d2,
                            "{tag} w={w} avg={avg} st={st} h={h} pat={pat:?} off={off} ds={ds} s1s={s1s} s2s={s2s}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn independent_oracle_16bit() {
    diff_16(put_pixels2_l2_16, 2, false, "put_pixels2_l2_16");
    diff_16(avg_pixels2_l2_16, 2, true, "avg_pixels2_l2_16");
    diff_16(put_pixels4_l2_16, 4, false, "put_pixels4_l2_16");
    diff_16(avg_pixels4_l2_16, 4, true, "avg_pixels4_l2_16");
    diff_16(put_pixels8_l2_16, 8, false, "put_pixels8_l2_16");
    diff_16(avg_pixels8_l2_16, 8, true, "avg_pixels8_l2_16");
    diff_16(put_pixels16_l2_16, 16, false, "put_pixels16_l2_16");
    diff_16(avg_pixels16_l2_16, 16, true, "avg_pixels16_l2_16");
}

// ---------------------------------------------------------------------------
// 3. rnd_avg helpers (word op == per-lane op)
// ---------------------------------------------------------------------------

#[test]
fn rnd_avg_helpers_match_per_lane() {
    let mut l = Lcg::new(0xFEED_FACE);
    for _ in 0..20000 {
        let a = l.byte() as u32 | ((l.byte() as u32) << 8) | ((l.byte() as u32) << 16) | ((l.byte() as u32) << 24);
        let b = l.byte() as u32 | ((l.byte() as u32) << 8) | ((l.byte() as u32) << 16) | ((l.byte() as u32) << 24);
        let mut r = 0u32;
        let mut n = 0u32;
        for k in 0..4 {
            let xa = ((a >> (8 * k)) & 0xFF) as u8;
            let ya = ((b >> (8 * k)) & 0xFF) as u8;
            r |= u32::from(avg_byte(xa, ya)) << (8 * k);
            n |= u32::from(((u32::from(xa) + u32::from(ya)) >> 1) as u8) << (8 * k);
        }
        assert_eq!(rnd_avg32(a, b), r, "rnd_avg32 {a:x} {b:x}");
        assert_eq!(no_rnd_avg32(a, b), n, "no_rnd_avg32 {a:x} {b:x}");

        let mut a64 = 0u64;
        let mut b64 = 0u64;
        for k in 0..4 {
            a64 |= u64::from(l.byte() as u16 as u64 | ((l.byte() as u16 as u64) << 8)) << (16 * k);
            b64 |= u64::from(l.byte() as u16 as u64 | ((l.byte() as u16 as u64) << 8)) << (16 * k);
        }
        let mut r64 = 0u64;
        let mut n64 = 0u64;
        for k in 0..4 {
            let xa = ((a64 >> (16 * k)) & 0xFFFF) as u16;
            let ya = ((b64 >> (16 * k)) & 0xFFFF) as u16;
            r64 |= u64::from(((u32::from(xa) + u32::from(ya) + 1) >> 1) as u16) << (16 * k);
            n64 |= u64::from(((u32::from(xa) + u32::from(ya)) >> 1) as u16) << (16 * k);
        }
        assert_eq!(rnd_avg64(a64, b64), r64, "rnd_avg64 {a64:x} {b64:x}");
        assert_eq!(no_rnd_avg64(a64, b64), n64, "no_rnd_avg64 {a64:x} {b64:x}");
    }
}

// ---------------------------------------------------------------------------
// 4. Hand-computed hex fixtures
// ---------------------------------------------------------------------------

#[test]
fn hex_fixtures() {
    // put_pixels2_l2_8, 2x2, stride 2: src1 = [0,0, 255,255],
    // src2 = [255,255, 0,0] -> rounded avg [128,128, 128,128].
    // (0+255+1)>>1 = 128; (255+0+1)>>1 = 128.
    let src1 = unhex("0000ffff");
    let src2 = unhex("ffff0000");
    let mut dst = unhex("00000000");
    put_pixels2_l2_8(&mut dst, &src1, &src2, 2, 2, 2, 2);
    assert_eq!(dst, unhex("80808080"), "put_pixels2_l2_8 2x2");

    // avg variant: dst starts at 0x00, v = 128, avg(128, 0) = 64.
    let mut dst = unhex("00000000");
    avg_pixels2_l2_8(&mut dst, &src1, &src2, 2, 2, 2, 2);
    assert_eq!(dst, unhex("40404040"), "avg_pixels2_l2_8 2x2");

    // put_pixels4_l2_8, 1 row of 4: src1=[10,20,30,40], src2=[1,2,3,4]
    // -> [(10+1+1)/2,(20+2+1)/2,(30+3+1)/2,(40+4+1)/2] = [6,11,17,22].
    let src1 = unhex("0a141e28");
    let src2 = unhex("01020304");
    let mut dst = unhex("00000000");
    put_pixels4_l2_8(&mut dst, &src1, &src2, 4, 4, 4, 1);
    assert_eq!(dst, unhex("060b1116"), "put_pixels4_l2_8 1x4");

    // put_pixels8_l2_8, 1 row of 8: all-0x00 vs all-0xFF -> 0x80 x8.
    let src1 = unhex("0000000000000000");
    let src2 = unhex("ffffffffffffffff");
    let mut dst = unhex("0000000000000000");
    put_pixels8_l2_8(&mut dst, &src1, &src2, 8, 8, 8, 1);
    assert_eq!(dst, unhex("8080808080808080"), "put_pixels8_l2_8 1x8");

    // put_pixels16_l2_8 = two pixels8 passes: 16 bytes 0x00 vs 0xFF -> 0x80 x16.
    let src1 = unhex("00000000000000000000000000000000");
    let src2 = unhex("ffffffffffffffffffffffffffffffff");
    let mut dst = unhex("00000000000000000000000000000000");
    put_pixels16_l2_8(&mut dst, &src1, &src2, 16, 16, 16, 1);
    assert_eq!(dst, unhex("80808080808080808080808080808080"), "put_pixels16_l2_8 1x16");

    // ff_put_pixels8_l2_8 (int strides) == put_pixels8_l2_8.
    let mut dst = unhex("0000000000000000");
    ff_put_pixels8_l2_8(&mut dst, &src1, &src2, 8, 8, 8, 1);
    assert_eq!(dst, unhex("8080808080808080"), "ff_put_pixels8_l2_8");

    // 16-bit: put_pixels2_l2_16, 2 u16 pixels (4 bytes): 0x0000,0x0000 vs
    // 0xFFFF,0xFFFF -> 0x8000,0x8000.  little-endian bytes:
    // src1 = 00 00 00 00, src2 = ff ff ff ff -> dst = 00 80 00 80.
    let src1 = unhex("00000000");
    let src2 = unhex("ffffffff");
    let mut dst = unhex("00000000");
    put_pixels2_l2_16(&mut dst, &src1, &src2, 4, 4, 4, 1);
    assert_eq!(dst, unhex("00800080"), "put_pixels2_l2_16 2px");

    // 16-bit avg: v = 0x8000, dst 0x0000 -> (0x8000+0+1)>>1 = 0x4000.
    let mut dst = unhex("00000000");
    avg_pixels2_l2_16(&mut dst, &src1, &src2, 4, 4, 4, 1);
    assert_eq!(dst, unhex("00400040"), "avg_pixels2_l2_16 2px");
}

// ---------------------------------------------------------------------------
// 5. Edge cases
// ---------------------------------------------------------------------------

#[test]
fn edge_cases() {
    // h <= 0 writes nothing (all kernels).
    let src = [0x5Au8; 256];
    let mut untouched = [0xA5u8; 256];
    put_pixels16_l2_8(&mut untouched, &src, &src, 16, 16, 16, 0);
    avg_pixels16_l2_8(&mut untouched, &src, &src, 16, 16, 16, -3);
    put_pixels8_l2_16(&mut untouched, &src, &src, 16, 16, 16, 0);
    avg_pixels2_l2_16(&mut untouched, &src, &src, 2, 2, 2, -1);
    assert!(untouched.iter().all(|&v| v == 0xA5), "h<=0 must be a no-op");

    // ff_put_pixels8_l2_8 with h <= 0 is a no-op.
    let mut untouched = [0xA5u8; 256];
    ff_put_pixels8_l2_8(&mut untouched, &src, &src, 16, 16, 16, 0);
    assert!(untouched.iter().all(|&v| v == 0xA5));

    // Negative stride is rejected (a Rust slice cannot address before its start).
    // Covered by the two `#[should_panic]` tests below.
}

#[test]
#[should_panic(expected = "negative stride")]
fn negative_dst_stride_rejected() {
    let src = [0x5Au8; 256];
    let mut block = [0u8; 256];
    put_pixels8_l2_8(&mut block, &src, &src, -16, 16, 16, 2);
}

#[test]
#[should_panic(expected = "negative stride")]
fn negative_src_stride_rejected() {
    let src = [0x5Au8; 256];
    let mut block = [0u8; 256];
    avg_pixels4_l2_8(&mut block, &src, &src, 4, -4, 4, 2);
}

// ---------------------------------------------------------------------------
// 6. Real ffmpeg / ffprobe
// ---------------------------------------------------------------------------

/// Run `<bin> -version` and return stdout (empty on failure).
fn version_output(bin: &Path) -> Option<String> {
    Command::new(bin)
        .arg("-version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// True when a `-version` transcript belongs to the workspace's own CLI
/// rather than a real FFmpeg build.
fn is_rustmpeg(version: &str) -> bool {
    version.to_ascii_lowercase().contains("rustmpeg")
}

/// Walk `PATH` for `name` (e.g. `ffmpeg`), skipping `target/` directories
/// and any binary whose `-version` mentions `rustmpeg`; require a real
/// `9.1` build.
fn find_system_oracle(name: &str) -> Option<(PathBuf, String)> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe.as_str());
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            continue;
        }
        if let Some(v) = version_output(&cand) {
            if !is_rustmpeg(&v) && v.contains("9.1") {
                return Some((cand, v));
            }
        }
    }
    None
}

/// Encode + decode a clip with the real 9.1 binary; return the decoded
/// raw yuv420p bytes.
fn roundtrip(ffmpeg: &Path, dir: &Path, codec: &str, fmt: &str, tag: &str) -> Vec<u8> {
    let bin = dir.join(format!("{tag}.{fmt}"));
    let yuv = dir.join(format!("{tag}.yuv"));
    let enc = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=25",
            "-frames:v",
            "3",
            "-c:v",
            codec,
            "-q:v",
            "2",
            "-f",
            fmt,
            "-y",
        ])
        .arg(&bin)
        .output()
        .expect("ffmpeg encode");
    assert!(
        enc.status.success(),
        "ffmpeg {codec} encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    assert!(bin.is_file() && bin.metadata().unwrap().len() > 0);
    let dec = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&bin)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-y"])
        .arg(&yuv)
        .output()
        .expect("ffmpeg decode");
    assert!(
        dec.status.success(),
        "ffmpeg {codec} decode failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    std::fs::read(&yuv).unwrap()
}

/// The CLI cannot reach the internal `l2` kernels, so this is a functional
/// smoke test: WMV2 (uses `ff_put_pixels8_l2_8` via mspel) and MPEG-4
/// (uses `*_l2` via qpel) round trips must produce 3 frames and a
/// non-empty picture.
#[test]
fn system_oracle() {
    let Some((ffmpeg, ver)) = find_system_oracle("ffmpeg") else {
        eprintln!("system_oracle: no real ffmpeg 9.1 on PATH, skipping");
        return;
    };
    eprintln!("system_oracle: using {} ({})", ffmpeg.display(), ver.lines().next().unwrap_or(""));
    let _ = find_system_oracle("ffprobe"); // ffprobe is present in a real build

    let dir = std::env::temp_dir().join(format!("rustmpeg_hpel_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // 64x64 yuv420p = 64*64 + 2*32*32 = 6144 bytes per frame.
    for (codec, fmt) in [("wmv2", "asf"), ("mpeg4", "mp4")] {
        let bytes = roundtrip(&ffmpeg, &dir, codec, fmt, codec);
        assert_eq!(bytes.len(), 3 * 6144, "{codec} decoded frame count");
        assert!(
            bytes.iter().any(|&b| b != 0),
            "{codec} decoded picture is non-empty"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
