//! Oracle tests for `rustmpeg_codecs_video::hqxdsp` — literal port of
//! `libavcodec/hqxdsp.c` + `libavcodec/hqxdsp.h` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).** The fixtures were produced by
//!    compiling the *verbatim* release/9.1 `libavcodec/hqxdsp.c` (with the
//!    verbatim `hqxdsp.h` and only `libavutil/common.h` stubbed — `av_cold`
//!    empty, `av_clip_uintp2_c` = the upstream body) into a standalone C
//!    harness with `gcc -O2 -fwrapv`.  Every case is dispatched through
//!    `HQXDSPContext.idct_put` after `ff_hqxdsp_init()`, exactly like
//!    `libavcodec/hqx.c`'s `put_blocks()`.  The harness runs 2660
//!    deterministic cases (18 byte-strides 0..=256 incl. odd / tiny /
//!    zero, 80 block patterns incl. all-zero / all-`i16::MIN` /
//!    all-`i16::MAX` / single-nonzero at each of the 64 positions /
//!    checkerboard / ramp / random, 10 quantiser patterns incl. the verbatim
//!    luma / chroma tables, 5 destination fills, a 22-value DC sweep, a
//!    120-case hash sweep and 8 context-(re)init cases) and prints a
//!    `<kind> c=<n> s=<stride> bp=<block> qp=<quant> pf=<fill> fnv=<FNV-1a 64> b0=<first 8 bytes> last=<last 8 bytes>`
//!    digest line per case, hashing the WHOLE destination buffer (canaries
//!    included) so stray writes are caught.  12 raw byte fixtures with full
//!    input + output buffers are compared byte for byte.
//!
//! 2. **Live FFmpeg 9.1 oracle (runs when a system `ffmpeg` is on `PATH`).**
//!    Walks `PATH`, skipping binaries whose `-version` mentions `rustmpeg`
//!    (the workspace's own CLI can shadow the system one).  Validates the
//!    oracle build (version 9.1, `hqx` decoder present, `ffprobe` 9.1), the
//!    `-cpuflags 0` C path, and an end-to-end HQX decode: a minimal AVI
//!    (video fourcc `CHQX`, the tag `libavformat/riff.c` maps to
//!    `AV_CODEC_ID_HQX`) wrapping the FATE `hqx422` packet is decoded by the
//!    oracle `ffmpeg` and compared byte-exactly against this crate's
//!    `HqxDecoder` — the sole consumer of the HQX IDCT family.  The SIMD
//!    path and the `-cpuflags 0` C path must agree bit-exactly.
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -I . -o harness harness.c hqxdsp.c
//! ./harness     > transcript.txt   # 2660 digest lines
//! ./harness raw > raw.txt          # 12 raw hex lines
//! ```
//! then paste the two files into the constants below.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_raw_string_hashes,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::hqxdsp::{ff_hqxdsp_init, HqxDspContext};

/// Destination buffer size of the digest oracle (matches `DST_SIZE`).
const DST_SIZE: usize = 4096;
/// Work-region offset inside the destination buffer (`DST_OFF`).
const DST_OFF: usize = 16;
/// Raw-fixture destination buffer size (`RAW_DST_SIZE`).
const RAW_DST_SIZE: usize = 1024;
/// Raw-fixture work-region offset (`RAW_DST_OFF`).
const RAW_DST_OFF: usize = 16;

/// Leading canary value (`CANARY_A`).
const CANARY_A: u16 = 0xA5A5;
/// Trailing canary value (`CANARY_B`).
const CANARY_B: u16 = 0x5A5A;

/// `STRIDES` (byte strides, 18 values).
const STRIDES: [isize; 18] = [
    0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 256,
];
/// Number of strides (`NS`).
const NS: usize = 18;
/// Number of block patterns (`NB`).
const NB: usize = 80;
/// Number of quantiser patterns (`NQ`).
const NQ: usize = 10;
/// Number of pixel fills (`PF`).
const PF: usize = 5;
/// Number of DC sweep values (`NDCS`).
const NDCS: usize = 22;

/// `DCS` (22 values).
const DCS: [i32; NDCS] = [
    0,
    1,
    -1,
    0x7FF,
    -0x800,
    0x800,
    -0x801,
    32767,
    -32768,
    12345,
    -12345,
    16384,
    -16384,
    4095,
    -4096,
    0x2000,
    -0x2000,
    0x4000,
    -0x4000,
    0x7FFF,
    -0x8000,
    0x0FFF,
];

/// `hqx_quant_luma`, verbatim from `libavcodec/hqx.c`.
const QUANT_LUMA: [u8; 64] = [
    16, 16, 16, 19, 19, 19, 42, 44, 16, 16, 19, 19, 19, 38, 43, 45, 16, 19, 19, 19, 40, 41, 45, 48,
    19, 19, 19, 40, 41, 42, 46, 49, 19, 19, 40, 41, 42, 43, 48, 101, 19, 38, 41, 42, 43, 44, 98,
    104, 42, 43, 45, 46, 48, 98, 109, 116, 44, 45, 48, 49, 101, 104, 116, 123,
];

/// `hqx_quant_chroma`, verbatim from `libavcodec/hqx.c`.
const QUANT_CHROMA: [u8; 64] = [
    16, 16, 19, 25, 26, 26, 42, 44, 16, 19, 25, 25, 26, 38, 43, 91, 19, 25, 26, 27, 40, 41, 91, 96,
    25, 25, 27, 40, 41, 84, 93, 197, 26, 26, 40, 41, 84, 86, 191, 203, 26, 38, 41, 84, 86, 177,
    197, 209, 42, 43, 91, 93, 191, 197, 219, 232, 44, 91, 96, 197, 203, 209, 232, 246,
];

// ------------------------------------------------------------------ PRNG

/// `hash32` from the C harness (SplitMix-style 32-bit finaliser).
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// `lcg_next` from the C harness: 32-bit LCG.
fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// `fill_u8`: high byte per LCG step.
fn fill_u8(p: &mut [u8], seed: u32) {
    let mut s = seed;
    for b in p.iter_mut() {
        s = lcg_next(&mut s);
        *b = (s >> 24) as u8;
    }
}

/// `fill_i16`: low 16 bits per LCG step.
fn fill_i16(p: &mut [i16], seed: u32) {
    let mut s = seed;
    for v in p.iter_mut() {
        s = lcg_next(&mut s);
        *v = (s & 0xFFFF) as u16 as i16;
    }
}

/// `fill_u16`: low 16 bits per LCG step.
fn fill_u16(p: &mut [u16], seed: u32) {
    let mut s = seed;
    for v in p.iter_mut() {
        s = lcg_next(&mut s);
        *v = s as u16;
    }
}

/// FNV-1a 64, as in the C harness.
fn fnv1a(p: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

// ------------------------------------------------------------------ cases

/// Block patterns 0..=79 (mirrors `make_block` in the C harness).
fn make_block(blk: &mut [i16; 64], bp: i32, seed: u32) {
    match bp {
        0 => blk.fill(0),
        1 => blk.fill(i16::MIN),
        2 => blk.fill(i16::MAX),
        3 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = if i & 1 != 0 { -1 } else { 1 };
            }
        }
        4 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = (i as i32 * 1000 - 32000) as i16;
            }
        }
        5..=68 => {
            blk.fill(0);
            blk[(bp - 5) as usize] = 30000;
        }
        69 => fill_i16(blk, seed),
        70 => fill_i16(blk, seed ^ 0x5555_AAAA),
        71 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = if i & 1 != 0 { i16::MAX } else { i16::MIN };
            }
        }
        72 => blk.fill(0x800),
        73 => blk.fill(-0x800),
        74 => blk.fill(0x7FF),
        75 => blk.fill(-0x801),
        76 => fill_i16(blk, seed ^ 0xDEAD_BEEF),
        77 => blk.fill(0x1000),
        78 => blk.fill(-0x1000),
        79 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = if i & 1 != 0 { -0x800 } else { 0x800 };
            }
        }
        _ => unreachable!("block pattern {bp}"),
    }
}

/// Quantiser patterns 0..=9 (mirrors `make_quant`).
fn make_quant(q: &mut [u8; 64], qp: i32, seed: u32) {
    match qp {
        0 => q.copy_from_slice(&QUANT_LUMA),
        1 => q.copy_from_slice(&QUANT_CHROMA),
        2 => q.fill(0),
        3 => q.fill(255),
        4 => q.fill(1),
        5 => {
            for (i, v) in q.iter_mut().enumerate() {
                *v = i as u8;
            }
        }
        6 => fill_u8(q, seed),
        7 => q.fill(16),
        8 => q.fill(123),
        9 => {
            for (i, v) in q.iter_mut().enumerate() {
                *v = (i * 7) as u8;
            }
        }
        _ => unreachable!("quant pattern {qp}"),
    }
}

/// `work_len`: number of `u16`s the kernel can touch for a byte stride.
fn work_len(stride: isize) -> usize {
    (7 * (stride >> 1) + 8) as usize
}

/// Destination buffer prep: leading canary, work region fill, trailing
/// canary (mirrors `prep_dst`).
fn prep_dst(dst: &mut [u16], stride: isize, pf: i32, seed: u32) {
    let work = work_len(stride);
    dst[..DST_OFF].fill(CANARY_A);
    match pf {
        0 => fill_u16(&mut dst[DST_OFF..DST_OFF + work], seed),
        1 => dst[DST_OFF..DST_OFF + work].fill(0x0000),
        2 => dst[DST_OFF..DST_OFF + work].fill(0xFFFF),
        3 => dst[DST_OFF..DST_OFF + work].fill(0x2020),
        4 => {
            for (i, v) in dst[DST_OFF..DST_OFF + work].iter_mut().enumerate() {
                *v = (i * 7) as u16;
            }
        }
        _ => unreachable!("pixel fill {pf}"),
    }
    dst[DST_OFF + work..].fill(CANARY_B);
}

/// Mirrors the C harness's `Transcript` / `run_case` / `run_dc` /
/// `emit_digest`.  `case_no` is the global case counter and seeds derive
/// from it, exactly like the C globals.
struct Transcript {
    out: String,
    case_no: i32,
}

impl Transcript {
    fn new() -> Self {
        Self {
            out: String::new(),
            case_no: 0,
        }
    }

    fn emit(&mut self, kind: &str, extra: &str, dst: &[u16]) {
        let bytes: Vec<u8> = dst.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b0 = hex(&bytes[..8]);
        let last = hex(&bytes[bytes.len() - 8..]);
        writeln!(
            self.out,
            "{kind} c={} {extra}fnv={:016x} b0={b0} last={last}",
            self.case_no,
            fnv1a(&bytes)
        )
        .unwrap();
    }

    fn run_case(
        &mut self,
        ctx: &HqxDspContext,
        kind: &str,
        stride: isize,
        bp: i32,
        qp: i32,
        pf: i32,
    ) {
        let c = self.case_no as u32;
        let mut block = [0i16; 64];
        let mut quant = [0u8; 64];
        let mut dst = [0u16; DST_SIZE];
        make_block(&mut block, bp, 0x1234_5678 ^ c);
        make_quant(&mut quant, qp, 0x9ABC_DEF0 ^ c);
        prep_dst(&mut dst, stride, pf, 0x1111_1111 ^ c);
        (ctx.idct_put)(&mut dst[DST_OFF..], stride, &mut block, &quant);
        let extra = format!("s={stride} bp={bp} qp={qp} pf={pf} ");
        self.emit(kind, &extra, &dst);
        self.case_no += 1;
    }

    fn run_dc(&mut self, ctx: &HqxDspContext, stride: isize, dc: i32, qp: i32, pf: i32) {
        let c = self.case_no as u32;
        let mut block = [0i16; 64];
        let mut quant = [0u8; 64];
        let mut dst = [0u16; DST_SIZE];
        fill_i16(&mut block, 0x1234_5678 ^ c);
        block[0] = dc as i16;
        make_quant(&mut quant, qp, 0x9ABC_DEF0 ^ c);
        prep_dst(&mut dst, stride, pf, 0x1111_1111 ^ c);
        (ctx.idct_put)(&mut dst[DST_OFF..], stride, &mut block, &quant);
        let extra = format!("s={stride} dc={dc} qp={qp} pf={pf} ");
        self.emit("idct_dc", &extra, &dst);
        self.case_no += 1;
    }
}

/// Case battery, in the exact order of the C harness's `main`.
fn run_all_cases(t: &mut Transcript) {
    let mut ctx = HqxDspContext::default();
    ff_hqxdsp_init(&mut ctx);

    // 1. stride x block pattern, qp=0 pf=0.
    for &s in &STRIDES {
        for bp in 0..NB as i32 {
            t.run_case(&ctx, "idct_put", s, bp, 0, 0);
        }
    }
    // 2. stride x quant pattern, bp=69 pf=0.
    for &s in &STRIDES {
        for qp in 0..NQ as i32 {
            t.run_case(&ctx, "idct_put", s, 69, qp, 0);
        }
    }
    // 3. stride x pixel fill, bp=69 qp=0.
    for &s in &STRIDES {
        for pf in 0..PF as i32 {
            t.run_case(&ctx, "idct_put", s, 69, 0, pf);
        }
    }
    // 4. block pattern x quant pattern at stride 16.
    for bp in 0..NB as i32 {
        for qp in 0..NQ as i32 {
            t.run_case(&ctx, "idct_put", 16, bp, qp, 0);
        }
    }
    // 5. DC sweep.
    for &dc in &DCS {
        t.run_dc(&ctx, 16, dc, 0, 0);
    }
    // 6. hash sweep.
    for i in 0..120u32 {
        let h1 = hash32(i * 6 + 1);
        let h2 = hash32(i * 6 + 2);
        let h3 = hash32(i * 6 + 3);
        let h4 = hash32(i * 6 + 4);
        t.run_case(
            &ctx,
            "idct_put",
            STRIDES[(h1 % NS as u32) as usize],
            (h2 % NB as u32) as i32,
            (h3 % NQ as u32) as i32,
            (h4 % PF as u32) as i32,
        );
    }
    // 7. context (re)init dispatch.
    for i in 0..8usize {
        let mut c2 = HqxDspContext::default();
        ff_hqxdsp_init(&mut c2);
        t.run_case(&c2, "ctx", STRIDES[i * 2], 69, (i % NQ) as i32, (i % PF) as i32);
    }
}

/// The 2660-line digest transcript produced by the C harness.
const ORACLE_TRANSCRIPT: &str = r#"idct_put c=0 s=0 bp=0 qp=0 pf=0 fnv=dcc742ea76bd11e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1 s=0 bp=1 qp=0 pf=0 fnv=eb57a028b852c422 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2 s=0 bp=2 qp=0 pf=0 fnv=3abf2e87005f389e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=3 s=0 bp=3 qp=0 pf=0 fnv=3b60cce42b4511a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=4 s=0 bp=4 qp=0 pf=0 fnv=9c9f16b6d1281ba6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=5 s=0 bp=5 qp=0 pf=0 fnv=e9502a6cf4156ca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=6 s=0 bp=6 qp=0 pf=0 fnv=c85429001b59c543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=7 s=0 bp=7 qp=0 pf=0 fnv=4403a043bdb0846b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=8 s=0 bp=8 qp=0 pf=0 fnv=b140717dc2b33a3f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=9 s=0 bp=9 qp=0 pf=0 fnv=20ac19adbd765c9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=10 s=0 bp=10 qp=0 pf=0 fnv=c61959f523d456af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=11 s=0 bp=11 qp=0 pf=0 fnv=5478689cb6c042d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=12 s=0 bp=12 qp=0 pf=0 fnv=2eccbcf166b5fa62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=13 s=0 bp=13 qp=0 pf=0 fnv=adf41172f52cf1c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=14 s=0 bp=14 qp=0 pf=0 fnv=fdf199c8db45d7c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=15 s=0 bp=15 qp=0 pf=0 fnv=05af7533f6e934fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=16 s=0 bp=16 qp=0 pf=0 fnv=c29576784981c003 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=17 s=0 bp=17 qp=0 pf=0 fnv=65025a70a16535db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=18 s=0 bp=18 qp=0 pf=0 fnv=2041d5d2cb7d5e74 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=19 s=0 bp=19 qp=0 pf=0 fnv=254becbfe396f397 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=20 s=0 bp=20 qp=0 pf=0 fnv=87d7cbb9dd5bd014 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=21 s=0 bp=21 qp=0 pf=0 fnv=276731b6acc17c93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=22 s=0 bp=22 qp=0 pf=0 fnv=2c6a0e3d62e4f517 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=23 s=0 bp=23 qp=0 pf=0 fnv=b98f783b6861050b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=24 s=0 bp=24 qp=0 pf=0 fnv=1a3333e0abfae7d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=25 s=0 bp=25 qp=0 pf=0 fnv=975109eb9de99ae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=26 s=0 bp=26 qp=0 pf=0 fnv=b53110133005a9af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=27 s=0 bp=27 qp=0 pf=0 fnv=b1c28a3d4dbd056b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=28 s=0 bp=28 qp=0 pf=0 fnv=4abfed6bfa00ff93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=29 s=0 bp=29 qp=0 pf=0 fnv=a2783a3e73d1e703 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=30 s=0 bp=30 qp=0 pf=0 fnv=c0477157e8832687 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=31 s=0 bp=31 qp=0 pf=0 fnv=e2a67faa0230d587 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=32 s=0 bp=32 qp=0 pf=0 fnv=9bf9283eb9cd8837 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=33 s=0 bp=33 qp=0 pf=0 fnv=3d8c0e4fd5fef28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=34 s=0 bp=34 qp=0 pf=0 fnv=f70ecdec36bf5437 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=35 s=0 bp=35 qp=0 pf=0 fnv=6ee8a09172e620ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=36 s=0 bp=36 qp=0 pf=0 fnv=46d038d73bf81f27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=37 s=0 bp=37 qp=0 pf=0 fnv=ef8b055e5f58f893 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=38 s=0 bp=38 qp=0 pf=0 fnv=3f6bf88bc540ff03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=39 s=0 bp=39 qp=0 pf=0 fnv=ac778a2b155c3117 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=40 s=0 bp=40 qp=0 pf=0 fnv=d3317b918cf62623 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=41 s=0 bp=41 qp=0 pf=0 fnv=dde69d7ea7f4609b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=42 s=0 bp=42 qp=0 pf=0 fnv=0cf53cd064fa3c8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=43 s=0 bp=43 qp=0 pf=0 fnv=3e78a6bfbdfb8f4f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=44 s=0 bp=44 qp=0 pf=0 fnv=afdc8ed1383818cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=45 s=0 bp=45 qp=0 pf=0 fnv=e9502a6cf4156ca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=46 s=0 bp=46 qp=0 pf=0 fnv=6e2bec7eafd23b17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=47 s=0 bp=47 qp=0 pf=0 fnv=67a34aed3c1e4e0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=48 s=0 bp=48 qp=0 pf=0 fnv=52fcf746cca99163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=49 s=0 bp=49 qp=0 pf=0 fnv=20ac19adbd765c9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=50 s=0 bp=50 qp=0 pf=0 fnv=332762dcd5e15bba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=51 s=0 bp=51 qp=0 pf=0 fnv=c76379f0e92bb117 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=52 s=0 bp=52 qp=0 pf=0 fnv=fd072227789a1c22 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=53 s=0 bp=53 qp=0 pf=0 fnv=93abb8504267f8d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=54 s=0 bp=54 qp=0 pf=0 fnv=dbeb80e0ee1f2eef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=55 s=0 bp=55 qp=0 pf=0 fnv=789e1927a4ab4d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=56 s=0 bp=56 qp=0 pf=0 fnv=a48bba71d35d68e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=57 s=0 bp=57 qp=0 pf=0 fnv=d4b1474903fe8623 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=58 s=0 bp=58 qp=0 pf=0 fnv=0a8c24e5efe99eff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=59 s=0 bp=59 qp=0 pf=0 fnv=0500da8928d6979b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=60 s=0 bp=60 qp=0 pf=0 fnv=1e4c042a72cf8217 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=61 s=0 bp=61 qp=0 pf=0 fnv=fdcbdcd620ea8763 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=62 s=0 bp=62 qp=0 pf=0 fnv=c19d1e162784a87b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=63 s=0 bp=63 qp=0 pf=0 fnv=8850bf2e97b58ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=64 s=0 bp=64 qp=0 pf=0 fnv=900b0e631ccdbdd7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=65 s=0 bp=65 qp=0 pf=0 fnv=dde69d7ea7f4609b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=66 s=0 bp=66 qp=0 pf=0 fnv=a2544d0f894b5697 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=67 s=0 bp=67 qp=0 pf=0 fnv=926158c36bf2496b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=68 s=0 bp=68 qp=0 pf=0 fnv=e4862f97c9d3eb6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=69 s=0 bp=69 qp=0 pf=0 fnv=2d674c9d5229fb4e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=70 s=0 bp=70 qp=0 pf=0 fnv=e397a710651f3b9e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=71 s=0 bp=71 qp=0 pf=0 fnv=e2452112ff3df65b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=72 s=0 bp=72 qp=0 pf=0 fnv=dc1bacf4f0e92afd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=73 s=0 bp=73 qp=0 pf=0 fnv=be8cea3fc1a25988 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=74 s=0 bp=74 qp=0 pf=0 fnv=10997b11941c899f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=75 s=0 bp=75 qp=0 pf=0 fnv=1e64c18a985afb5d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=76 s=0 bp=76 qp=0 pf=0 fnv=8f790494e7c002b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=77 s=0 bp=77 qp=0 pf=0 fnv=6adf3dd60c0e84ea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=78 s=0 bp=78 qp=0 pf=0 fnv=40548a4fe62a03d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=79 s=0 bp=79 qp=0 pf=0 fnv=e1ae0d3e5debce19 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=80 s=1 bp=0 qp=0 pf=0 fnv=dcc742ea76bd11e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=81 s=1 bp=1 qp=0 pf=0 fnv=eb57a028b852c422 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=82 s=1 bp=2 qp=0 pf=0 fnv=3abf2e87005f389e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=83 s=1 bp=3 qp=0 pf=0 fnv=3b60cce42b4511a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=84 s=1 bp=4 qp=0 pf=0 fnv=9c9f16b6d1281ba6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=85 s=1 bp=5 qp=0 pf=0 fnv=e9502a6cf4156ca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=86 s=1 bp=6 qp=0 pf=0 fnv=c85429001b59c543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=87 s=1 bp=7 qp=0 pf=0 fnv=4403a043bdb0846b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=88 s=1 bp=8 qp=0 pf=0 fnv=b140717dc2b33a3f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=89 s=1 bp=9 qp=0 pf=0 fnv=20ac19adbd765c9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=90 s=1 bp=10 qp=0 pf=0 fnv=c61959f523d456af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=91 s=1 bp=11 qp=0 pf=0 fnv=5478689cb6c042d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=92 s=1 bp=12 qp=0 pf=0 fnv=2eccbcf166b5fa62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=93 s=1 bp=13 qp=0 pf=0 fnv=adf41172f52cf1c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=94 s=1 bp=14 qp=0 pf=0 fnv=fdf199c8db45d7c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=95 s=1 bp=15 qp=0 pf=0 fnv=05af7533f6e934fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=96 s=1 bp=16 qp=0 pf=0 fnv=c29576784981c003 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=97 s=1 bp=17 qp=0 pf=0 fnv=65025a70a16535db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=98 s=1 bp=18 qp=0 pf=0 fnv=2041d5d2cb7d5e74 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=99 s=1 bp=19 qp=0 pf=0 fnv=254becbfe396f397 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=100 s=1 bp=20 qp=0 pf=0 fnv=87d7cbb9dd5bd014 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=101 s=1 bp=21 qp=0 pf=0 fnv=276731b6acc17c93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=102 s=1 bp=22 qp=0 pf=0 fnv=2c6a0e3d62e4f517 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=103 s=1 bp=23 qp=0 pf=0 fnv=b98f783b6861050b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=104 s=1 bp=24 qp=0 pf=0 fnv=1a3333e0abfae7d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=105 s=1 bp=25 qp=0 pf=0 fnv=975109eb9de99ae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=106 s=1 bp=26 qp=0 pf=0 fnv=b53110133005a9af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=107 s=1 bp=27 qp=0 pf=0 fnv=b1c28a3d4dbd056b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=108 s=1 bp=28 qp=0 pf=0 fnv=4abfed6bfa00ff93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=109 s=1 bp=29 qp=0 pf=0 fnv=a2783a3e73d1e703 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=110 s=1 bp=30 qp=0 pf=0 fnv=c0477157e8832687 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=111 s=1 bp=31 qp=0 pf=0 fnv=e2a67faa0230d587 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=112 s=1 bp=32 qp=0 pf=0 fnv=9bf9283eb9cd8837 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=113 s=1 bp=33 qp=0 pf=0 fnv=3d8c0e4fd5fef28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=114 s=1 bp=34 qp=0 pf=0 fnv=f70ecdec36bf5437 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=115 s=1 bp=35 qp=0 pf=0 fnv=6ee8a09172e620ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=116 s=1 bp=36 qp=0 pf=0 fnv=46d038d73bf81f27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=117 s=1 bp=37 qp=0 pf=0 fnv=ef8b055e5f58f893 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=118 s=1 bp=38 qp=0 pf=0 fnv=3f6bf88bc540ff03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=119 s=1 bp=39 qp=0 pf=0 fnv=ac778a2b155c3117 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=120 s=1 bp=40 qp=0 pf=0 fnv=d3317b918cf62623 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=121 s=1 bp=41 qp=0 pf=0 fnv=dde69d7ea7f4609b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=122 s=1 bp=42 qp=0 pf=0 fnv=0cf53cd064fa3c8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=123 s=1 bp=43 qp=0 pf=0 fnv=3e78a6bfbdfb8f4f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=124 s=1 bp=44 qp=0 pf=0 fnv=afdc8ed1383818cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=125 s=1 bp=45 qp=0 pf=0 fnv=e9502a6cf4156ca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=126 s=1 bp=46 qp=0 pf=0 fnv=6e2bec7eafd23b17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=127 s=1 bp=47 qp=0 pf=0 fnv=67a34aed3c1e4e0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=128 s=1 bp=48 qp=0 pf=0 fnv=52fcf746cca99163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=129 s=1 bp=49 qp=0 pf=0 fnv=20ac19adbd765c9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=130 s=1 bp=50 qp=0 pf=0 fnv=332762dcd5e15bba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=131 s=1 bp=51 qp=0 pf=0 fnv=c76379f0e92bb117 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=132 s=1 bp=52 qp=0 pf=0 fnv=fd072227789a1c22 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=133 s=1 bp=53 qp=0 pf=0 fnv=93abb8504267f8d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=134 s=1 bp=54 qp=0 pf=0 fnv=dbeb80e0ee1f2eef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=135 s=1 bp=55 qp=0 pf=0 fnv=789e1927a4ab4d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=136 s=1 bp=56 qp=0 pf=0 fnv=a48bba71d35d68e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=137 s=1 bp=57 qp=0 pf=0 fnv=d4b1474903fe8623 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=138 s=1 bp=58 qp=0 pf=0 fnv=0a8c24e5efe99eff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=139 s=1 bp=59 qp=0 pf=0 fnv=0500da8928d6979b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=140 s=1 bp=60 qp=0 pf=0 fnv=1e4c042a72cf8217 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=141 s=1 bp=61 qp=0 pf=0 fnv=fdcbdcd620ea8763 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=142 s=1 bp=62 qp=0 pf=0 fnv=c19d1e162784a87b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=143 s=1 bp=63 qp=0 pf=0 fnv=8850bf2e97b58ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=144 s=1 bp=64 qp=0 pf=0 fnv=900b0e631ccdbdd7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=145 s=1 bp=65 qp=0 pf=0 fnv=dde69d7ea7f4609b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=146 s=1 bp=66 qp=0 pf=0 fnv=a2544d0f894b5697 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=147 s=1 bp=67 qp=0 pf=0 fnv=926158c36bf2496b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=148 s=1 bp=68 qp=0 pf=0 fnv=e4862f97c9d3eb6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=149 s=1 bp=69 qp=0 pf=0 fnv=d9cc12a1dfcc5491 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=150 s=1 bp=70 qp=0 pf=0 fnv=bb316ee338bd24f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=151 s=1 bp=71 qp=0 pf=0 fnv=e2452112ff3df65b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=152 s=1 bp=72 qp=0 pf=0 fnv=dc1bacf4f0e92afd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=153 s=1 bp=73 qp=0 pf=0 fnv=be8cea3fc1a25988 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=154 s=1 bp=74 qp=0 pf=0 fnv=10997b11941c899f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=155 s=1 bp=75 qp=0 pf=0 fnv=1e64c18a985afb5d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=156 s=1 bp=76 qp=0 pf=0 fnv=722e7c34850e4171 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=157 s=1 bp=77 qp=0 pf=0 fnv=6adf3dd60c0e84ea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=158 s=1 bp=78 qp=0 pf=0 fnv=40548a4fe62a03d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=159 s=1 bp=79 qp=0 pf=0 fnv=e1ae0d3e5debce19 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=160 s=2 bp=0 qp=0 pf=0 fnv=9a1d44a12e31abf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=161 s=2 bp=1 qp=0 pf=0 fnv=13a0d364788c975b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=162 s=2 bp=2 qp=0 pf=0 fnv=50f6d0eea24eabf5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=163 s=2 bp=3 qp=0 pf=0 fnv=e34c0aa68ef4cf8d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=164 s=2 bp=4 qp=0 pf=0 fnv=cfa62f04b1d6dd70 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=165 s=2 bp=5 qp=0 pf=0 fnv=81caec0da30ce73b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=166 s=2 bp=6 qp=0 pf=0 fnv=2d9c407e4922b39b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=167 s=2 bp=7 qp=0 pf=0 fnv=5787889a259c6743 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=168 s=2 bp=8 qp=0 pf=0 fnv=ee065dc0b7c0acf1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=169 s=2 bp=9 qp=0 pf=0 fnv=643dba464535df7d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=170 s=2 bp=10 qp=0 pf=0 fnv=36410a9d3be8efa1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=171 s=2 bp=11 qp=0 pf=0 fnv=a86561a4d07a11f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=172 s=2 bp=12 qp=0 pf=0 fnv=4b64963e5ae42300 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=173 s=2 bp=13 qp=0 pf=0 fnv=ade770b50dd5a108 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=174 s=2 bp=14 qp=0 pf=0 fnv=9f7c25ae501304ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=175 s=2 bp=15 qp=0 pf=0 fnv=0d5ec394abb38e0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=176 s=2 bp=16 qp=0 pf=0 fnv=9a2b32fb970c2521 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=177 s=2 bp=17 qp=0 pf=0 fnv=099610b8abad7d1c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=178 s=2 bp=18 qp=0 pf=0 fnv=be387289dd35e270 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=179 s=2 bp=19 qp=0 pf=0 fnv=fd1c5e6e8f749bf5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=180 s=2 bp=20 qp=0 pf=0 fnv=5b0b61aed8611694 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=181 s=2 bp=21 qp=0 pf=0 fnv=d9ba870091f9fce1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=182 s=2 bp=22 qp=0 pf=0 fnv=77931c12be4718d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=183 s=2 bp=23 qp=0 pf=0 fnv=391110fb54c490db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=184 s=2 bp=24 qp=0 pf=0 fnv=5ca5c5b9aa722523 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=185 s=2 bp=25 qp=0 pf=0 fnv=5a3a30213260d771 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=186 s=2 bp=26 qp=0 pf=0 fnv=fa465b66330dfdce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=187 s=2 bp=27 qp=0 pf=0 fnv=1365e5c2aaa94926 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=188 s=2 bp=28 qp=0 pf=0 fnv=b03a0b20b5d66f2a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=189 s=2 bp=29 qp=0 pf=0 fnv=6e59d3526b05ace1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=190 s=2 bp=30 qp=0 pf=0 fnv=6becc097b6cc3ae8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=191 s=2 bp=31 qp=0 pf=0 fnv=e20cfefd105e44dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=192 s=2 bp=32 qp=0 pf=0 fnv=06e101c8bd145481 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=193 s=2 bp=33 qp=0 pf=0 fnv=4263f59ee39348af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=194 s=2 bp=34 qp=0 pf=0 fnv=88fb3625fc0189a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=195 s=2 bp=35 qp=0 pf=0 fnv=bfad18cb7d3702b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=196 s=2 bp=36 qp=0 pf=0 fnv=5ec056140dcfb4d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=197 s=2 bp=37 qp=0 pf=0 fnv=db8d2148352a6b3d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=198 s=2 bp=38 qp=0 pf=0 fnv=4b1439f7122e8d55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=199 s=2 bp=39 qp=0 pf=0 fnv=7d94c438164a18e4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=200 s=2 bp=40 qp=0 pf=0 fnv=bd8a6f8cfd9f8d15 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=201 s=2 bp=41 qp=0 pf=0 fnv=9692af5e762ee7eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=202 s=2 bp=42 qp=0 pf=0 fnv=5b8d0ff4b41dae8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=203 s=2 bp=43 qp=0 pf=0 fnv=7759e07e5e5447f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=204 s=2 bp=44 qp=0 pf=0 fnv=fe64ace9f2ad415e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=205 s=2 bp=45 qp=0 pf=0 fnv=fa03240e653c5ada b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=206 s=2 bp=46 qp=0 pf=0 fnv=6d73bf712c94ff62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=207 s=2 bp=47 qp=0 pf=0 fnv=2ffd0a881d14251f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=208 s=2 bp=48 qp=0 pf=0 fnv=dbe20ab2b29d5240 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=209 s=2 bp=49 qp=0 pf=0 fnv=5361638bef8e03fd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=210 s=2 bp=50 qp=0 pf=0 fnv=55f97e3f460a8868 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=211 s=2 bp=51 qp=0 pf=0 fnv=111801b9d2b6f0a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=212 s=2 bp=52 qp=0 pf=0 fnv=30bf3660afcd4367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=213 s=2 bp=53 qp=0 pf=0 fnv=0d6499cc289f0ee0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=214 s=2 bp=54 qp=0 pf=0 fnv=fcf2bb35cb927a69 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=215 s=2 bp=55 qp=0 pf=0 fnv=14909859c10403d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=216 s=2 bp=56 qp=0 pf=0 fnv=44bfa9ad71b9b727 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=217 s=2 bp=57 qp=0 pf=0 fnv=e6b03f1cfc3cde55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=218 s=2 bp=58 qp=0 pf=0 fnv=1a18011f320c5364 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=219 s=2 bp=59 qp=0 pf=0 fnv=5732d13641ebd21b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=220 s=2 bp=60 qp=0 pf=0 fnv=ce65e304745d00b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=221 s=2 bp=61 qp=0 pf=0 fnv=8b59341f8d650aaf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=222 s=2 bp=62 qp=0 pf=0 fnv=d1da4b81a7239d58 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=223 s=2 bp=63 qp=0 pf=0 fnv=745b32d18906d8a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=224 s=2 bp=64 qp=0 pf=0 fnv=795ec8468b5046aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=225 s=2 bp=65 qp=0 pf=0 fnv=a42fca655a29ad37 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=226 s=2 bp=66 qp=0 pf=0 fnv=b9694c80646a080d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=227 s=2 bp=67 qp=0 pf=0 fnv=928fa57286c98f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=228 s=2 bp=68 qp=0 pf=0 fnv=6f20465513e2bf0d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=229 s=2 bp=69 qp=0 pf=0 fnv=fcc4a727581c7ca0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=230 s=2 bp=70 qp=0 pf=0 fnv=964aa646af4331ee b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=231 s=2 bp=71 qp=0 pf=0 fnv=7e376d7147fe5e84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=232 s=2 bp=72 qp=0 pf=0 fnv=28781427893277b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=233 s=2 bp=73 qp=0 pf=0 fnv=71c5b56bb57c9522 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=234 s=2 bp=74 qp=0 pf=0 fnv=7326727572aa426b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=235 s=2 bp=75 qp=0 pf=0 fnv=bb7072eb18ad31bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=236 s=2 bp=76 qp=0 pf=0 fnv=dd24ec701bb3f208 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=237 s=2 bp=77 qp=0 pf=0 fnv=27a5794c992b188f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=238 s=2 bp=78 qp=0 pf=0 fnv=3d9af65cd614bef5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=239 s=2 bp=79 qp=0 pf=0 fnv=53823328b13894f8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=240 s=3 bp=0 qp=0 pf=0 fnv=9a1d44a12e31abf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=241 s=3 bp=1 qp=0 pf=0 fnv=13a0d364788c975b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=242 s=3 bp=2 qp=0 pf=0 fnv=50f6d0eea24eabf5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=243 s=3 bp=3 qp=0 pf=0 fnv=e34c0aa68ef4cf8d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=244 s=3 bp=4 qp=0 pf=0 fnv=cfa62f04b1d6dd70 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=245 s=3 bp=5 qp=0 pf=0 fnv=81caec0da30ce73b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=246 s=3 bp=6 qp=0 pf=0 fnv=2d9c407e4922b39b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=247 s=3 bp=7 qp=0 pf=0 fnv=5787889a259c6743 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=248 s=3 bp=8 qp=0 pf=0 fnv=ee065dc0b7c0acf1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=249 s=3 bp=9 qp=0 pf=0 fnv=643dba464535df7d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=250 s=3 bp=10 qp=0 pf=0 fnv=36410a9d3be8efa1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=251 s=3 bp=11 qp=0 pf=0 fnv=a86561a4d07a11f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=252 s=3 bp=12 qp=0 pf=0 fnv=4b64963e5ae42300 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=253 s=3 bp=13 qp=0 pf=0 fnv=ade770b50dd5a108 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=254 s=3 bp=14 qp=0 pf=0 fnv=9f7c25ae501304ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=255 s=3 bp=15 qp=0 pf=0 fnv=0d5ec394abb38e0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=256 s=3 bp=16 qp=0 pf=0 fnv=9a2b32fb970c2521 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=257 s=3 bp=17 qp=0 pf=0 fnv=099610b8abad7d1c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=258 s=3 bp=18 qp=0 pf=0 fnv=be387289dd35e270 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=259 s=3 bp=19 qp=0 pf=0 fnv=fd1c5e6e8f749bf5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=260 s=3 bp=20 qp=0 pf=0 fnv=5b0b61aed8611694 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=261 s=3 bp=21 qp=0 pf=0 fnv=d9ba870091f9fce1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=262 s=3 bp=22 qp=0 pf=0 fnv=77931c12be4718d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=263 s=3 bp=23 qp=0 pf=0 fnv=391110fb54c490db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=264 s=3 bp=24 qp=0 pf=0 fnv=5ca5c5b9aa722523 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=265 s=3 bp=25 qp=0 pf=0 fnv=5a3a30213260d771 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=266 s=3 bp=26 qp=0 pf=0 fnv=fa465b66330dfdce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=267 s=3 bp=27 qp=0 pf=0 fnv=1365e5c2aaa94926 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=268 s=3 bp=28 qp=0 pf=0 fnv=b03a0b20b5d66f2a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=269 s=3 bp=29 qp=0 pf=0 fnv=6e59d3526b05ace1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=270 s=3 bp=30 qp=0 pf=0 fnv=6becc097b6cc3ae8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=271 s=3 bp=31 qp=0 pf=0 fnv=e20cfefd105e44dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=272 s=3 bp=32 qp=0 pf=0 fnv=06e101c8bd145481 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=273 s=3 bp=33 qp=0 pf=0 fnv=4263f59ee39348af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=274 s=3 bp=34 qp=0 pf=0 fnv=88fb3625fc0189a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=275 s=3 bp=35 qp=0 pf=0 fnv=bfad18cb7d3702b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=276 s=3 bp=36 qp=0 pf=0 fnv=5ec056140dcfb4d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=277 s=3 bp=37 qp=0 pf=0 fnv=db8d2148352a6b3d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=278 s=3 bp=38 qp=0 pf=0 fnv=4b1439f7122e8d55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=279 s=3 bp=39 qp=0 pf=0 fnv=7d94c438164a18e4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=280 s=3 bp=40 qp=0 pf=0 fnv=bd8a6f8cfd9f8d15 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=281 s=3 bp=41 qp=0 pf=0 fnv=9692af5e762ee7eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=282 s=3 bp=42 qp=0 pf=0 fnv=5b8d0ff4b41dae8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=283 s=3 bp=43 qp=0 pf=0 fnv=7759e07e5e5447f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=284 s=3 bp=44 qp=0 pf=0 fnv=fe64ace9f2ad415e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=285 s=3 bp=45 qp=0 pf=0 fnv=fa03240e653c5ada b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=286 s=3 bp=46 qp=0 pf=0 fnv=6d73bf712c94ff62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=287 s=3 bp=47 qp=0 pf=0 fnv=2ffd0a881d14251f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=288 s=3 bp=48 qp=0 pf=0 fnv=dbe20ab2b29d5240 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=289 s=3 bp=49 qp=0 pf=0 fnv=5361638bef8e03fd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=290 s=3 bp=50 qp=0 pf=0 fnv=55f97e3f460a8868 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=291 s=3 bp=51 qp=0 pf=0 fnv=111801b9d2b6f0a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=292 s=3 bp=52 qp=0 pf=0 fnv=30bf3660afcd4367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=293 s=3 bp=53 qp=0 pf=0 fnv=0d6499cc289f0ee0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=294 s=3 bp=54 qp=0 pf=0 fnv=fcf2bb35cb927a69 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=295 s=3 bp=55 qp=0 pf=0 fnv=14909859c10403d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=296 s=3 bp=56 qp=0 pf=0 fnv=44bfa9ad71b9b727 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=297 s=3 bp=57 qp=0 pf=0 fnv=e6b03f1cfc3cde55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=298 s=3 bp=58 qp=0 pf=0 fnv=1a18011f320c5364 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=299 s=3 bp=59 qp=0 pf=0 fnv=5732d13641ebd21b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=300 s=3 bp=60 qp=0 pf=0 fnv=ce65e304745d00b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=301 s=3 bp=61 qp=0 pf=0 fnv=8b59341f8d650aaf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=302 s=3 bp=62 qp=0 pf=0 fnv=d1da4b81a7239d58 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=303 s=3 bp=63 qp=0 pf=0 fnv=745b32d18906d8a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=304 s=3 bp=64 qp=0 pf=0 fnv=795ec8468b5046aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=305 s=3 bp=65 qp=0 pf=0 fnv=a42fca655a29ad37 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=306 s=3 bp=66 qp=0 pf=0 fnv=b9694c80646a080d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=307 s=3 bp=67 qp=0 pf=0 fnv=928fa57286c98f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=308 s=3 bp=68 qp=0 pf=0 fnv=6f20465513e2bf0d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=309 s=3 bp=69 qp=0 pf=0 fnv=be476bd4159fbaf0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=310 s=3 bp=70 qp=0 pf=0 fnv=4cfc56e2f4cbf05d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=311 s=3 bp=71 qp=0 pf=0 fnv=7e376d7147fe5e84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=312 s=3 bp=72 qp=0 pf=0 fnv=28781427893277b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=313 s=3 bp=73 qp=0 pf=0 fnv=71c5b56bb57c9522 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=314 s=3 bp=74 qp=0 pf=0 fnv=7326727572aa426b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=315 s=3 bp=75 qp=0 pf=0 fnv=bb7072eb18ad31bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=316 s=3 bp=76 qp=0 pf=0 fnv=eda50e3b4087a649 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=317 s=3 bp=77 qp=0 pf=0 fnv=27a5794c992b188f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=318 s=3 bp=78 qp=0 pf=0 fnv=3d9af65cd614bef5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=319 s=3 bp=79 qp=0 pf=0 fnv=53823328b13894f8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=320 s=4 bp=0 qp=0 pf=0 fnv=90385f614d221643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=321 s=4 bp=1 qp=0 pf=0 fnv=de197a905445cbfc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=322 s=4 bp=2 qp=0 pf=0 fnv=0e4d987266e6aaed b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=323 s=4 bp=3 qp=0 pf=0 fnv=44916460cf9c07af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=324 s=4 bp=4 qp=0 pf=0 fnv=27ac41c051965fb5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=325 s=4 bp=5 qp=0 pf=0 fnv=9f3ef5e5a045f853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=326 s=4 bp=6 qp=0 pf=0 fnv=fd7ab0b189aa6093 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=327 s=4 bp=7 qp=0 pf=0 fnv=d065fd686d89aa13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=328 s=4 bp=8 qp=0 pf=0 fnv=34c137719808a52f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=329 s=4 bp=9 qp=0 pf=0 fnv=f1c6676a91d6ef75 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=330 s=4 bp=10 qp=0 pf=0 fnv=08b1848603cae289 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=331 s=4 bp=11 qp=0 pf=0 fnv=1ff5c430296e2068 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=332 s=4 bp=12 qp=0 pf=0 fnv=9ecc1a211ad09167 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=333 s=4 bp=13 qp=0 pf=0 fnv=9f17b710a4fedf1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=334 s=4 bp=14 qp=0 pf=0 fnv=328c868f456720f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=335 s=4 bp=15 qp=0 pf=0 fnv=7156d58bcb3b93ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=336 s=4 bp=16 qp=0 pf=0 fnv=0cb51280e66f54d1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=337 s=4 bp=17 qp=0 pf=0 fnv=708193cdfa225f55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=338 s=4 bp=18 qp=0 pf=0 fnv=849792d1d5e9d515 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=339 s=4 bp=19 qp=0 pf=0 fnv=8fc242d6f9f3b941 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=340 s=4 bp=20 qp=0 pf=0 fnv=635c73ce53aff69d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=341 s=4 bp=21 qp=0 pf=0 fnv=1ea064b04026ecdf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=342 s=4 bp=22 qp=0 pf=0 fnv=1a4eeefdbba594d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=343 s=4 bp=23 qp=0 pf=0 fnv=d97ff52df0410400 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=344 s=4 bp=24 qp=0 pf=0 fnv=7aa6e464bb6c8e3d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=345 s=4 bp=25 qp=0 pf=0 fnv=dd2d6e8c123b789d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=346 s=4 bp=26 qp=0 pf=0 fnv=8da1f497dfa8712a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=347 s=4 bp=27 qp=0 pf=0 fnv=2db6cf9f5506adf6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=348 s=4 bp=28 qp=0 pf=0 fnv=5e1faf88dbb1969a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=349 s=4 bp=29 qp=0 pf=0 fnv=c4db2b0ac24bf9e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=350 s=4 bp=30 qp=0 pf=0 fnv=3e0098bfd3e86f42 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=351 s=4 bp=31 qp=0 pf=0 fnv=d83f6279ac893eef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=352 s=4 bp=32 qp=0 pf=0 fnv=c89f02945cc6f3aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=353 s=4 bp=33 qp=0 pf=0 fnv=536599c0ecfd36e1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=354 s=4 bp=34 qp=0 pf=0 fnv=6d4496e1218f67fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=355 s=4 bp=35 qp=0 pf=0 fnv=9a8f79a84caa67aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=356 s=4 bp=36 qp=0 pf=0 fnv=d39222b849657cf5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=357 s=4 bp=37 qp=0 pf=0 fnv=38613f2d6b5c2437 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=358 s=4 bp=38 qp=0 pf=0 fnv=9677fda84c0300b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=359 s=4 bp=39 qp=0 pf=0 fnv=5239af7d287726ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=360 s=4 bp=40 qp=0 pf=0 fnv=bad4466888f76576 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=361 s=4 bp=41 qp=0 pf=0 fnv=c12e206d34333f25 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=362 s=4 bp=42 qp=0 pf=0 fnv=1e6efe733140fee0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=363 s=4 bp=43 qp=0 pf=0 fnv=074183b186dcc9ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=364 s=4 bp=44 qp=0 pf=0 fnv=cbd70c60a318d4bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=365 s=4 bp=45 qp=0 pf=0 fnv=0f07ec213168bf2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=366 s=4 bp=46 qp=0 pf=0 fnv=97b94a64eb5f5b70 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=367 s=4 bp=47 qp=0 pf=0 fnv=5475b4ea00ba52e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=368 s=4 bp=48 qp=0 pf=0 fnv=d20ccd195c30c4dc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=369 s=4 bp=49 qp=0 pf=0 fnv=f0f8f9d4031bcdc1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=370 s=4 bp=50 qp=0 pf=0 fnv=ed7613cecc918667 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=371 s=4 bp=51 qp=0 pf=0 fnv=784c0b4600ef1109 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=372 s=4 bp=52 qp=0 pf=0 fnv=43ffbc454f38b7b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=373 s=4 bp=53 qp=0 pf=0 fnv=7716f2aba56c639f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=374 s=4 bp=54 qp=0 pf=0 fnv=897a4db038df4b03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=375 s=4 bp=55 qp=0 pf=0 fnv=1e47c820fae818b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=376 s=4 bp=56 qp=0 pf=0 fnv=6b9acdd3ab4f600f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=377 s=4 bp=57 qp=0 pf=0 fnv=804f32b895224e25 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=378 s=4 bp=58 qp=0 pf=0 fnv=96971651092f2b32 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=379 s=4 bp=59 qp=0 pf=0 fnv=cb2937303ee95d45 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=380 s=4 bp=60 qp=0 pf=0 fnv=0802cb63bcb7edd0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=381 s=4 bp=61 qp=0 pf=0 fnv=d74ee0020e285fa7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=382 s=4 bp=62 qp=0 pf=0 fnv=7186aae9cef08734 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=383 s=4 bp=63 qp=0 pf=0 fnv=5463c66fcbaafea3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=384 s=4 bp=64 qp=0 pf=0 fnv=70c00b0c4abcea11 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=385 s=4 bp=65 qp=0 pf=0 fnv=d1ab45d27a8c1dcd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=386 s=4 bp=66 qp=0 pf=0 fnv=7075bc2a58255f91 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=387 s=4 bp=67 qp=0 pf=0 fnv=d6a5c0cce0b7a711 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=388 s=4 bp=68 qp=0 pf=0 fnv=6b606a488a4d444d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=389 s=4 bp=69 qp=0 pf=0 fnv=1d6c9b4d7c738a0a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=390 s=4 bp=70 qp=0 pf=0 fnv=3d4173e9d5e45f9d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=391 s=4 bp=71 qp=0 pf=0 fnv=5ffe242831196b2c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=392 s=4 bp=72 qp=0 pf=0 fnv=04c9750d4f01b37e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=393 s=4 bp=73 qp=0 pf=0 fnv=df3b3f529881f58b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=394 s=4 bp=74 qp=0 pf=0 fnv=2dd3316dcf848ee4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=395 s=4 bp=75 qp=0 pf=0 fnv=7135e24b6d84bbab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=396 s=4 bp=76 qp=0 pf=0 fnv=019adf4a83bc8676 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=397 s=4 bp=77 qp=0 pf=0 fnv=28a94dfebbf0a501 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=398 s=4 bp=78 qp=0 pf=0 fnv=da529b86c7209e99 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=399 s=4 bp=79 qp=0 pf=0 fnv=25563f9de7f6abc5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=400 s=7 bp=0 qp=0 pf=0 fnv=bfa215040cd78553 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=401 s=7 bp=1 qp=0 pf=0 fnv=abefec7e59f25cdc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=402 s=7 bp=2 qp=0 pf=0 fnv=031e8d4d0ce4ea95 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=403 s=7 bp=3 qp=0 pf=0 fnv=3866d0f5afab1311 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=404 s=7 bp=4 qp=0 pf=0 fnv=8d166c1e4a83c727 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=405 s=7 bp=5 qp=0 pf=0 fnv=f95373829322a0ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=406 s=7 bp=6 qp=0 pf=0 fnv=ad9c42922c1058eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=407 s=7 bp=7 qp=0 pf=0 fnv=cd3f2eb991bd8279 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=408 s=7 bp=8 qp=0 pf=0 fnv=571d399d10bd30a7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=409 s=7 bp=9 qp=0 pf=0 fnv=b7b04acf8f2740ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=410 s=7 bp=10 qp=0 pf=0 fnv=210c5a743eb3fac1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=411 s=7 bp=11 qp=0 pf=0 fnv=295ce119f947918c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=412 s=7 bp=12 qp=0 pf=0 fnv=c685fa9957a956e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=413 s=7 bp=13 qp=0 pf=0 fnv=173db73fe89434b0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=414 s=7 bp=14 qp=0 pf=0 fnv=e631f7e7c9e25f65 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=415 s=7 bp=15 qp=0 pf=0 fnv=880ec2aa4c94ce1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=416 s=7 bp=16 qp=0 pf=0 fnv=3692653d0b4c1aba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=417 s=7 bp=17 qp=0 pf=0 fnv=6efd168591e46594 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=418 s=7 bp=18 qp=0 pf=0 fnv=0c14c4f0d5e098fc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=419 s=7 bp=19 qp=0 pf=0 fnv=8ce467bc164815f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=420 s=7 bp=20 qp=0 pf=0 fnv=73e8f4d8a89347dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=421 s=7 bp=21 qp=0 pf=0 fnv=b6db018113339abd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=422 s=7 bp=22 qp=0 pf=0 fnv=2a8cc2996b34f787 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=423 s=7 bp=23 qp=0 pf=0 fnv=30241dc56de98989 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=424 s=7 bp=24 qp=0 pf=0 fnv=550c63199e25f673 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=425 s=7 bp=25 qp=0 pf=0 fnv=73b6ef2daf16e8a1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=426 s=7 bp=26 qp=0 pf=0 fnv=3f181c5618caf51c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=427 s=7 bp=27 qp=0 pf=0 fnv=a1cb5bd09053330c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=428 s=7 bp=28 qp=0 pf=0 fnv=1c122a9444d70368 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=429 s=7 bp=29 qp=0 pf=0 fnv=6e8082c6235b3701 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=430 s=7 bp=30 qp=0 pf=0 fnv=0386cdb95b4e7441 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=431 s=7 bp=31 qp=0 pf=0 fnv=c666ee2df4d0935b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=432 s=7 bp=32 qp=0 pf=0 fnv=6fe733566bd290f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=433 s=7 bp=33 qp=0 pf=0 fnv=1557ae5087df02c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=434 s=7 bp=34 qp=0 pf=0 fnv=6dbc0c2ac9555498 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=435 s=7 bp=35 qp=0 pf=0 fnv=0a0b2ae9639e1ba6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=436 s=7 bp=36 qp=0 pf=0 fnv=c701d177c1794e1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=437 s=7 bp=37 qp=0 pf=0 fnv=4ff6fa80f2112651 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=438 s=7 bp=38 qp=0 pf=0 fnv=ef54788719548f09 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=439 s=7 bp=39 qp=0 pf=0 fnv=1fd9fa23a7fc5d89 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=440 s=7 bp=40 qp=0 pf=0 fnv=cd9e4a3e47f5f3fa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=441 s=7 bp=41 qp=0 pf=0 fnv=edf68cd5c9b869df b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=442 s=7 bp=42 qp=0 pf=0 fnv=6f22a53a5a755525 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=443 s=7 bp=43 qp=0 pf=0 fnv=abea03ec40f7bb9e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=444 s=7 bp=44 qp=0 pf=0 fnv=1256043760632b5d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=445 s=7 bp=45 qp=0 pf=0 fnv=4b07724f8d01c05a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=446 s=7 bp=46 qp=0 pf=0 fnv=cca70489b9b1978e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=447 s=7 bp=47 qp=0 pf=0 fnv=8b0fea97cf7b9631 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=448 s=7 bp=48 qp=0 pf=0 fnv=beda23f7b6be0c28 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=449 s=7 bp=49 qp=0 pf=0 fnv=601720ca2818a131 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=450 s=7 bp=50 qp=0 pf=0 fnv=693c84e5ae3dafd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=451 s=7 bp=51 qp=0 pf=0 fnv=ca8c43dbb52c9a37 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=452 s=7 bp=52 qp=0 pf=0 fnv=bad136d67b91cda9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=453 s=7 bp=53 qp=0 pf=0 fnv=d215189e472d0fb4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=454 s=7 bp=54 qp=0 pf=0 fnv=d3cc3b3b4ed09399 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=455 s=7 bp=55 qp=0 pf=0 fnv=7610865200892ddc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=456 s=7 bp=56 qp=0 pf=0 fnv=ab06b7f68ebb74d1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=457 s=7 bp=57 qp=0 pf=0 fnv=1380f63576740ebd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=458 s=7 bp=58 qp=0 pf=0 fnv=6c0d0dda533dfeaa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=459 s=7 bp=59 qp=0 pf=0 fnv=8ddc3de0dbe182a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=460 s=7 bp=60 qp=0 pf=0 fnv=9f0792c678d8087a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=461 s=7 bp=61 qp=0 pf=0 fnv=fd4791ad5c4b4803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=462 s=7 bp=62 qp=0 pf=0 fnv=4d51e39078a82511 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=463 s=7 bp=63 qp=0 pf=0 fnv=b8bbd319b9733b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=464 s=7 bp=64 qp=0 pf=0 fnv=349903748a4475c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=465 s=7 bp=65 qp=0 pf=0 fnv=47e38458441d411b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=466 s=7 bp=66 qp=0 pf=0 fnv=9178165af90ff405 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=467 s=7 bp=67 qp=0 pf=0 fnv=b7329622d469ed45 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=468 s=7 bp=68 qp=0 pf=0 fnv=c59c74f40cd4f904 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=469 s=7 bp=69 qp=0 pf=0 fnv=366bd6e5d446071e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=470 s=7 bp=70 qp=0 pf=0 fnv=046b97a8df8263c8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=471 s=7 bp=71 qp=0 pf=0 fnv=300625e7419bb353 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=472 s=7 bp=72 qp=0 pf=0 fnv=84dc9a1e08c028c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=473 s=7 bp=73 qp=0 pf=0 fnv=389a1aa1c49a0612 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=474 s=7 bp=74 qp=0 pf=0 fnv=b9bab513206a52b5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=475 s=7 bp=75 qp=0 pf=0 fnv=f002fa95c49494e1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=476 s=7 bp=76 qp=0 pf=0 fnv=c24c52f4b1559c5c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=477 s=7 bp=77 qp=0 pf=0 fnv=f154eb432045fd52 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=478 s=7 bp=78 qp=0 pf=0 fnv=d0bedda4636e42ec b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=479 s=7 bp=79 qp=0 pf=0 fnv=bae53c3828e13736 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=480 s=8 bp=0 qp=0 pf=0 fnv=c2318a67e7993823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=481 s=8 bp=1 qp=0 pf=0 fnv=cdfbe7b29761ebf0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=482 s=8 bp=2 qp=0 pf=0 fnv=94e8bbd04ff09653 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=483 s=8 bp=3 qp=0 pf=0 fnv=96f26fb198331aa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=484 s=8 bp=4 qp=0 pf=0 fnv=7282cbf40fc30aae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=485 s=8 bp=5 qp=0 pf=0 fnv=10daa952bd045183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=486 s=8 bp=6 qp=0 pf=0 fnv=e28ee41cc47e61ae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=487 s=8 bp=7 qp=0 pf=0 fnv=9e9d7df999144823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=488 s=8 bp=8 qp=0 pf=0 fnv=4d8e7c8e893615df b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=489 s=8 bp=9 qp=0 pf=0 fnv=e687e65393e9a85f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=490 s=8 bp=10 qp=0 pf=0 fnv=2280c7081890b9af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=491 s=8 bp=11 qp=0 pf=0 fnv=60fe7ba6c73ba03f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=492 s=8 bp=12 qp=0 pf=0 fnv=0fc3963ed0663a74 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=493 s=8 bp=13 qp=0 pf=0 fnv=82ab1ae7f4f5f5f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=494 s=8 bp=14 qp=0 pf=0 fnv=db00c0b38e379856 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=495 s=8 bp=15 qp=0 pf=0 fnv=46a8c1f25174cbd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=496 s=8 bp=16 qp=0 pf=0 fnv=0c6adcbe6317f7be b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=497 s=8 bp=17 qp=0 pf=0 fnv=c0f7dc72c73784bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=498 s=8 bp=18 qp=0 pf=0 fnv=3730c99fd7ae4c42 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=499 s=8 bp=19 qp=0 pf=0 fnv=97a7c7e5bc6bea1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=500 s=8 bp=20 qp=0 pf=0 fnv=aafa43d315ed2237 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=501 s=8 bp=21 qp=0 pf=0 fnv=b9e3e69985491fcb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=502 s=8 bp=22 qp=0 pf=0 fnv=c3b25dd42efac1d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=503 s=8 bp=23 qp=0 pf=0 fnv=c0c18949a8a5dbf7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=504 s=8 bp=24 qp=0 pf=0 fnv=94073b8bb7aa4211 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=505 s=8 bp=25 qp=0 pf=0 fnv=6a633311a1aa5253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=506 s=8 bp=26 qp=0 pf=0 fnv=9b4c2b33d8ac9daa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=507 s=8 bp=27 qp=0 pf=0 fnv=2b63030467ca3897 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=508 s=8 bp=28 qp=0 pf=0 fnv=7e2eab540bee0dac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=509 s=8 bp=29 qp=0 pf=0 fnv=b733c6bad2226543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=510 s=8 bp=30 qp=0 pf=0 fnv=3d79d34ddd5e9d92 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=511 s=8 bp=31 qp=0 pf=0 fnv=facc4348638ba36f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=512 s=8 bp=32 qp=0 pf=0 fnv=0dcf6d212d47c1f8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=513 s=8 bp=33 qp=0 pf=0 fnv=7f00a7257b3523b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=514 s=8 bp=34 qp=0 pf=0 fnv=b77cd5582f561d31 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=515 s=8 bp=35 qp=0 pf=0 fnv=a14cac733ff9cd6f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=516 s=8 bp=36 qp=0 pf=0 fnv=6f637643fed02ef9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=517 s=8 bp=37 qp=0 pf=0 fnv=f788939ea25f79db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=518 s=8 bp=38 qp=0 pf=0 fnv=bf9d5ceb9370fbb9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=519 s=8 bp=39 qp=0 pf=0 fnv=5eb03ed236e2a8d4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=520 s=8 bp=40 qp=0 pf=0 fnv=c08476114c6ff5be b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=521 s=8 bp=41 qp=0 pf=0 fnv=1fb6d7ef4a2b315f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=522 s=8 bp=42 qp=0 pf=0 fnv=89c080f06ffe4383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=523 s=8 bp=43 qp=0 pf=0 fnv=b38913b2606b304f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=524 s=8 bp=44 qp=0 pf=0 fnv=6adb2904691fae03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=525 s=8 bp=45 qp=0 pf=0 fnv=a9b53fe2212fa293 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=526 s=8 bp=46 qp=0 pf=0 fnv=bea4c1fd33830936 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=527 s=8 bp=47 qp=0 pf=0 fnv=2821ed212a7cf2ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=528 s=8 bp=48 qp=0 pf=0 fnv=6f533d7086d01128 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=529 s=8 bp=49 qp=0 pf=0 fnv=1b7cdec821689f2f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=530 s=8 bp=50 qp=0 pf=0 fnv=b05b53a4606e7780 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=531 s=8 bp=51 qp=0 pf=0 fnv=0c7e9089d56e9a1f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=532 s=8 bp=52 qp=0 pf=0 fnv=de99570f4d511a45 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=533 s=8 bp=53 qp=0 pf=0 fnv=c40a6306567f853b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=534 s=8 bp=54 qp=0 pf=0 fnv=2a59741889d26ba9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=535 s=8 bp=55 qp=0 pf=0 fnv=98652c108920f612 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=536 s=8 bp=56 qp=0 pf=0 fnv=6b9f8f8f029a4ab9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=537 s=8 bp=57 qp=0 pf=0 fnv=0090ffeca27c90e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=538 s=8 bp=58 qp=0 pf=0 fnv=cc8fbadbe5442a1e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=539 s=8 bp=59 qp=0 pf=0 fnv=2111d090c252af0f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=540 s=8 bp=60 qp=0 pf=0 fnv=dcbae462e8bb6f0e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=541 s=8 bp=61 qp=0 pf=0 fnv=f8ae93db21450e2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=542 s=8 bp=62 qp=0 pf=0 fnv=bcd7f670b09c0cf2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=543 s=8 bp=63 qp=0 pf=0 fnv=d46061bc9f20574a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=544 s=8 bp=64 qp=0 pf=0 fnv=f7761c1be9b36b5e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=545 s=8 bp=65 qp=0 pf=0 fnv=4018102ec962b757 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=546 s=8 bp=66 qp=0 pf=0 fnv=e182426a16b910db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=547 s=8 bp=67 qp=0 pf=0 fnv=a1ea1a989c526bc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=548 s=8 bp=68 qp=0 pf=0 fnv=64b5ebc65ff75ea7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=549 s=8 bp=69 qp=0 pf=0 fnv=8034582052980db4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=550 s=8 bp=70 qp=0 pf=0 fnv=2acf0a613b801858 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=551 s=8 bp=71 qp=0 pf=0 fnv=895c7ee165c584ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=552 s=8 bp=72 qp=0 pf=0 fnv=bafb908b8565a44f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=553 s=8 bp=73 qp=0 pf=0 fnv=c93989dfc0a4a7f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=554 s=8 bp=74 qp=0 pf=0 fnv=872c2d971d73ca37 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=555 s=8 bp=75 qp=0 pf=0 fnv=9513619be22ade57 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=556 s=8 bp=76 qp=0 pf=0 fnv=5a1ee186cf45ad85 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=557 s=8 bp=77 qp=0 pf=0 fnv=d48713fbabac6dc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=558 s=8 bp=78 qp=0 pf=0 fnv=5efb72a1ffb2ddbb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=559 s=8 bp=79 qp=0 pf=0 fnv=02a37f2616665f0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=560 s=15 bp=0 qp=0 pf=0 fnv=980ee0f285ebab93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=561 s=15 bp=1 qp=0 pf=0 fnv=f864e01106146e7d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=562 s=15 bp=2 qp=0 pf=0 fnv=af4f94bf256bf774 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=563 s=15 bp=3 qp=0 pf=0 fnv=f4285236512758d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=564 s=15 bp=4 qp=0 pf=0 fnv=3cee05ada72dfb47 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=565 s=15 bp=5 qp=0 pf=0 fnv=469dfffd6051718b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=566 s=15 bp=6 qp=0 pf=0 fnv=4c0d1a1c531f7381 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=567 s=15 bp=7 qp=0 pf=0 fnv=f7bb3df0362555cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=568 s=15 bp=8 qp=0 pf=0 fnv=6fd1821386b63b2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=569 s=15 bp=9 qp=0 pf=0 fnv=c8fe059aa2bd2761 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=570 s=15 bp=10 qp=0 pf=0 fnv=0aad7dd4cf635eab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=571 s=15 bp=11 qp=0 pf=0 fnv=a319cf24f2f6ed42 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=572 s=15 bp=12 qp=0 pf=0 fnv=622aef14cc701eda b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=573 s=15 bp=13 qp=0 pf=0 fnv=0b027d366204c3c0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=574 s=15 bp=14 qp=0 pf=0 fnv=7a3586e995d8d440 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=575 s=15 bp=15 qp=0 pf=0 fnv=337b9f88e5891483 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=576 s=15 bp=16 qp=0 pf=0 fnv=2cbd10560aff0d3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=577 s=15 bp=17 qp=0 pf=0 fnv=8536e0207c9bb128 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=578 s=15 bp=18 qp=0 pf=0 fnv=cd9e2c8ea5b207a1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=579 s=15 bp=19 qp=0 pf=0 fnv=9d017b434d1c3abd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=580 s=15 bp=20 qp=0 pf=0 fnv=2439b4d936a35d95 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=581 s=15 bp=21 qp=0 pf=0 fnv=27aac329631ab6b5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=582 s=15 bp=22 qp=0 pf=0 fnv=60bb52ab0489e061 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=583 s=15 bp=23 qp=0 pf=0 fnv=aad9e70af50f7c63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=584 s=15 bp=24 qp=0 pf=0 fnv=471c296a2440b019 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=585 s=15 bp=25 qp=0 pf=0 fnv=67a9b39da4a50601 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=586 s=15 bp=26 qp=0 pf=0 fnv=c03abcc464f836b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=587 s=15 bp=27 qp=0 pf=0 fnv=a3c1cb272ce9ffca b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=588 s=15 bp=28 qp=0 pf=0 fnv=36e05a8478582fe8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=589 s=15 bp=29 qp=0 pf=0 fnv=84d9d25a1e35d571 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=590 s=15 bp=30 qp=0 pf=0 fnv=980e07542547fae2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=591 s=15 bp=31 qp=0 pf=0 fnv=aa0a9575bdf0d101 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=592 s=15 bp=32 qp=0 pf=0 fnv=5421df43c55b03a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=593 s=15 bp=33 qp=0 pf=0 fnv=166f4c88259d993f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=594 s=15 bp=34 qp=0 pf=0 fnv=10919699a0a6e1ea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=595 s=15 bp=35 qp=0 pf=0 fnv=976d56d07a626a38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=596 s=15 bp=36 qp=0 pf=0 fnv=8b7b2b48c707278c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=597 s=15 bp=37 qp=0 pf=0 fnv=da80d8fe74722019 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=598 s=15 bp=38 qp=0 pf=0 fnv=0c265f2412645383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=599 s=15 bp=39 qp=0 pf=0 fnv=8de79d88b5b076cc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=600 s=15 bp=40 qp=0 pf=0 fnv=498614334e100453 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=601 s=15 bp=41 qp=0 pf=0 fnv=346df97a1b36fb13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=602 s=15 bp=42 qp=0 pf=0 fnv=d3d36f29c8a80a4d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=603 s=15 bp=43 qp=0 pf=0 fnv=adf7c7783ba1f174 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=604 s=15 bp=44 qp=0 pf=0 fnv=38aef9b435ffbc9c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=605 s=15 bp=45 qp=0 pf=0 fnv=c0f13a75b316081a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=606 s=15 bp=46 qp=0 pf=0 fnv=be7c4255c928b6a0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=607 s=15 bp=47 qp=0 pf=0 fnv=3d6edb93594e30d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=608 s=15 bp=48 qp=0 pf=0 fnv=47b6fe76f421253a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=609 s=15 bp=49 qp=0 pf=0 fnv=fae8307507aa58d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=610 s=15 bp=50 qp=0 pf=0 fnv=ac7b363995bf41d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=611 s=15 bp=51 qp=0 pf=0 fnv=9a4a7de2381f71ed b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=612 s=15 bp=52 qp=0 pf=0 fnv=d756563ef55caf25 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=613 s=15 bp=53 qp=0 pf=0 fnv=7e5ad2ce8da5f19c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=614 s=15 bp=54 qp=0 pf=0 fnv=05b844c1df81fe93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=615 s=15 bp=55 qp=0 pf=0 fnv=b1ddf5877f4c4a13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=616 s=15 bp=56 qp=0 pf=0 fnv=687680fa9f43d7bd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=617 s=15 bp=57 qp=0 pf=0 fnv=7ff0652ddc18b85d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=618 s=15 bp=58 qp=0 pf=0 fnv=8ea578b25a3edc8e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=619 s=15 bp=59 qp=0 pf=0 fnv=fd7704ade62c13a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=620 s=15 bp=60 qp=0 pf=0 fnv=d5522fc01bc51612 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=621 s=15 bp=61 qp=0 pf=0 fnv=51272375a1a6e70b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=622 s=15 bp=62 qp=0 pf=0 fnv=03a15b07a345e32e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=623 s=15 bp=63 qp=0 pf=0 fnv=4e6ab7b291c16d28 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=624 s=15 bp=64 qp=0 pf=0 fnv=822c6597ee1b24ac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=625 s=15 bp=65 qp=0 pf=0 fnv=be1078ca2badda77 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=626 s=15 bp=66 qp=0 pf=0 fnv=3194c203740b9a0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=627 s=15 bp=67 qp=0 pf=0 fnv=b855b16470d8e7ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=628 s=15 bp=68 qp=0 pf=0 fnv=08c70cb657e367c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=629 s=15 bp=69 qp=0 pf=0 fnv=b13b662ce00241c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=630 s=15 bp=70 qp=0 pf=0 fnv=0038893c3090cfd1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=631 s=15 bp=71 qp=0 pf=0 fnv=8a21620288b7b4b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=632 s=15 bp=72 qp=0 pf=0 fnv=4ff8cd00cc83258f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=633 s=15 bp=73 qp=0 pf=0 fnv=4b12906ab42ae42e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=634 s=15 bp=74 qp=0 pf=0 fnv=9185924aa2ebbd29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=635 s=15 bp=75 qp=0 pf=0 fnv=ec2fafffd1f5d7da b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=636 s=15 bp=76 qp=0 pf=0 fnv=65b07b97756fdf80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=637 s=15 bp=77 qp=0 pf=0 fnv=5ef00337f83a5884 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=638 s=15 bp=78 qp=0 pf=0 fnv=38e22c5a46f956d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=639 s=15 bp=79 qp=0 pf=0 fnv=b2956ed6675afb1a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=640 s=16 bp=0 qp=0 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=641 s=16 bp=1 qp=0 pf=0 fnv=d377e4b33fcbd9c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=642 s=16 bp=2 qp=0 pf=0 fnv=1c876262d141135c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=643 s=16 bp=3 qp=0 pf=0 fnv=7e7e8dfafab932b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=644 s=16 bp=4 qp=0 pf=0 fnv=b0327d47a23ff025 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=645 s=16 bp=5 qp=0 pf=0 fnv=34f747f949553f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=646 s=16 bp=6 qp=0 pf=0 fnv=3a90780c52fde963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=647 s=16 bp=7 qp=0 pf=0 fnv=98b66d4c0efcb423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=648 s=16 bp=8 qp=0 pf=0 fnv=75000ce23b6456c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=649 s=16 bp=9 qp=0 pf=0 fnv=9d7616238376fb23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=650 s=16 bp=10 qp=0 pf=0 fnv=0f84eb5df2160fc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=651 s=16 bp=11 qp=0 pf=0 fnv=f0c74edf48f9cfe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=652 s=16 bp=12 qp=0 pf=0 fnv=7cac736eca06a0a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=653 s=16 bp=13 qp=0 pf=0 fnv=6433d580449727c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=654 s=16 bp=14 qp=0 pf=0 fnv=38bf1395174341ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=655 s=16 bp=15 qp=0 pf=0 fnv=579c6fe37e35d463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=656 s=16 bp=16 qp=0 pf=0 fnv=dde9e2ba52b63def b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=657 s=16 bp=17 qp=0 pf=0 fnv=dbe7d255e59b59e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=658 s=16 bp=18 qp=0 pf=0 fnv=4b13540e4c90da53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=659 s=16 bp=19 qp=0 pf=0 fnv=fd2a46df2a0f7f5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=660 s=16 bp=20 qp=0 pf=0 fnv=ff73cb12a0bf5373 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=661 s=16 bp=21 qp=0 pf=0 fnv=0f3bcf78795c4a23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=662 s=16 bp=22 qp=0 pf=0 fnv=edca4cb1925d7433 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=663 s=16 bp=23 qp=0 pf=0 fnv=758c2ee03975943b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=664 s=16 bp=24 qp=0 pf=0 fnv=f9d08faf60ebadd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=665 s=16 bp=25 qp=0 pf=0 fnv=5e5e46a1f02934c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=666 s=16 bp=26 qp=0 pf=0 fnv=c7fee9526cc05e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=667 s=16 bp=27 qp=0 pf=0 fnv=93985137bbb84923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=668 s=16 bp=28 qp=0 pf=0 fnv=82da3f2e401869e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=669 s=16 bp=29 qp=0 pf=0 fnv=308136f7c9e862a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=670 s=16 bp=30 qp=0 pf=0 fnv=abfed689e8895103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=671 s=16 bp=31 qp=0 pf=0 fnv=ffc8fd0e55e3151b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=672 s=16 bp=32 qp=0 pf=0 fnv=354eb90926424ecb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=673 s=16 bp=33 qp=0 pf=0 fnv=d8b6ab6d53b94563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=674 s=16 bp=34 qp=0 pf=0 fnv=b2c8a797ff5f7ebf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=675 s=16 bp=35 qp=0 pf=0 fnv=4f63b91714505dc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=676 s=16 bp=36 qp=0 pf=0 fnv=e1cc1b8a561828ed b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=677 s=16 bp=37 qp=0 pf=0 fnv=164f2ab96a333923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=678 s=16 bp=38 qp=0 pf=0 fnv=6433f9465d7738b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=679 s=16 bp=39 qp=0 pf=0 fnv=9bde4cf377983d23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=680 s=16 bp=40 qp=0 pf=0 fnv=91ae8fa38445ff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=681 s=16 bp=41 qp=0 pf=0 fnv=ea6b50091c5ca723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=682 s=16 bp=42 qp=0 pf=0 fnv=ca61b9b6c74f80b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=683 s=16 bp=43 qp=0 pf=0 fnv=0d067cc794c91fc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=684 s=16 bp=44 qp=0 pf=0 fnv=c7d87955adc5f863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=685 s=16 bp=45 qp=0 pf=0 fnv=808d8776cce58323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=686 s=16 bp=46 qp=0 pf=0 fnv=7db6e125160eb34f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=687 s=16 bp=47 qp=0 pf=0 fnv=9672c3972fad8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=688 s=16 bp=48 qp=0 pf=0 fnv=99ca0d594f3d4737 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=689 s=16 bp=49 qp=0 pf=0 fnv=e8fca0793b32efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=690 s=16 bp=50 qp=0 pf=0 fnv=378bc17b2ef7da75 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=691 s=16 bp=51 qp=0 pf=0 fnv=8841152e45d8c103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=692 s=16 bp=52 qp=0 pf=0 fnv=d9281e484a8e774f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=693 s=16 bp=53 qp=0 pf=0 fnv=832697087dd85423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=694 s=16 bp=54 qp=0 pf=0 fnv=9ba59f7a677e7ed3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=695 s=16 bp=55 qp=0 pf=0 fnv=c067ed119f18ef63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=696 s=16 bp=56 qp=0 pf=0 fnv=162f30611c13de2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=697 s=16 bp=57 qp=0 pf=0 fnv=ec65ddb9e32955a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=698 s=16 bp=58 qp=0 pf=0 fnv=965ac5fb6c2e73db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=699 s=16 bp=59 qp=0 pf=0 fnv=3337ed3c95f03c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=700 s=16 bp=60 qp=0 pf=0 fnv=d93fcab7cf4b23b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=701 s=16 bp=61 qp=0 pf=0 fnv=0678c28bad7bc1d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=702 s=16 bp=62 qp=0 pf=0 fnv=e0f4c5e74b0c524b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=703 s=16 bp=63 qp=0 pf=0 fnv=970a39c49899ce17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=704 s=16 bp=64 qp=0 pf=0 fnv=8befbbab558c4ea7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=705 s=16 bp=65 qp=0 pf=0 fnv=21fb1e2367c244b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=706 s=16 bp=66 qp=0 pf=0 fnv=fc222c21004a2b17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=707 s=16 bp=67 qp=0 pf=0 fnv=a6264d262bbc549b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=708 s=16 bp=68 qp=0 pf=0 fnv=260d46625cca106b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=709 s=16 bp=69 qp=0 pf=0 fnv=9a3d6495c359026f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=710 s=16 bp=70 qp=0 pf=0 fnv=c0001e3567fd8648 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=711 s=16 bp=71 qp=0 pf=0 fnv=a89c5753dcce52b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=712 s=16 bp=72 qp=0 pf=0 fnv=b10dac81a1ed545e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=713 s=16 bp=73 qp=0 pf=0 fnv=c698bda10768c36a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=714 s=16 bp=74 qp=0 pf=0 fnv=5cd1ce85faef7a84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=715 s=16 bp=75 qp=0 pf=0 fnv=a90eb1632480e91e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=716 s=16 bp=76 qp=0 pf=0 fnv=08cb1810f32aa235 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=717 s=16 bp=77 qp=0 pf=0 fnv=e5864cd409e9e451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=718 s=16 bp=78 qp=0 pf=0 fnv=b7c5db3ba9c46b88 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=719 s=16 bp=79 qp=0 pf=0 fnv=81cb74b9a6689cc2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=720 s=17 bp=0 qp=0 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=721 s=17 bp=1 qp=0 pf=0 fnv=d377e4b33fcbd9c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=722 s=17 bp=2 qp=0 pf=0 fnv=1c876262d141135c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=723 s=17 bp=3 qp=0 pf=0 fnv=7e7e8dfafab932b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=724 s=17 bp=4 qp=0 pf=0 fnv=b0327d47a23ff025 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=725 s=17 bp=5 qp=0 pf=0 fnv=34f747f949553f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=726 s=17 bp=6 qp=0 pf=0 fnv=3a90780c52fde963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=727 s=17 bp=7 qp=0 pf=0 fnv=98b66d4c0efcb423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=728 s=17 bp=8 qp=0 pf=0 fnv=75000ce23b6456c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=729 s=17 bp=9 qp=0 pf=0 fnv=9d7616238376fb23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=730 s=17 bp=10 qp=0 pf=0 fnv=0f84eb5df2160fc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=731 s=17 bp=11 qp=0 pf=0 fnv=f0c74edf48f9cfe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=732 s=17 bp=12 qp=0 pf=0 fnv=7cac736eca06a0a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=733 s=17 bp=13 qp=0 pf=0 fnv=6433d580449727c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=734 s=17 bp=14 qp=0 pf=0 fnv=38bf1395174341ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=735 s=17 bp=15 qp=0 pf=0 fnv=579c6fe37e35d463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=736 s=17 bp=16 qp=0 pf=0 fnv=dde9e2ba52b63def b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=737 s=17 bp=17 qp=0 pf=0 fnv=dbe7d255e59b59e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=738 s=17 bp=18 qp=0 pf=0 fnv=4b13540e4c90da53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=739 s=17 bp=19 qp=0 pf=0 fnv=fd2a46df2a0f7f5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=740 s=17 bp=20 qp=0 pf=0 fnv=ff73cb12a0bf5373 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=741 s=17 bp=21 qp=0 pf=0 fnv=0f3bcf78795c4a23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=742 s=17 bp=22 qp=0 pf=0 fnv=edca4cb1925d7433 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=743 s=17 bp=23 qp=0 pf=0 fnv=758c2ee03975943b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=744 s=17 bp=24 qp=0 pf=0 fnv=f9d08faf60ebadd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=745 s=17 bp=25 qp=0 pf=0 fnv=5e5e46a1f02934c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=746 s=17 bp=26 qp=0 pf=0 fnv=c7fee9526cc05e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=747 s=17 bp=27 qp=0 pf=0 fnv=93985137bbb84923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=748 s=17 bp=28 qp=0 pf=0 fnv=82da3f2e401869e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=749 s=17 bp=29 qp=0 pf=0 fnv=308136f7c9e862a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=750 s=17 bp=30 qp=0 pf=0 fnv=abfed689e8895103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=751 s=17 bp=31 qp=0 pf=0 fnv=ffc8fd0e55e3151b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=752 s=17 bp=32 qp=0 pf=0 fnv=354eb90926424ecb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=753 s=17 bp=33 qp=0 pf=0 fnv=d8b6ab6d53b94563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=754 s=17 bp=34 qp=0 pf=0 fnv=b2c8a797ff5f7ebf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=755 s=17 bp=35 qp=0 pf=0 fnv=4f63b91714505dc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=756 s=17 bp=36 qp=0 pf=0 fnv=e1cc1b8a561828ed b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=757 s=17 bp=37 qp=0 pf=0 fnv=164f2ab96a333923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=758 s=17 bp=38 qp=0 pf=0 fnv=6433f9465d7738b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=759 s=17 bp=39 qp=0 pf=0 fnv=9bde4cf377983d23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=760 s=17 bp=40 qp=0 pf=0 fnv=91ae8fa38445ff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=761 s=17 bp=41 qp=0 pf=0 fnv=ea6b50091c5ca723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=762 s=17 bp=42 qp=0 pf=0 fnv=ca61b9b6c74f80b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=763 s=17 bp=43 qp=0 pf=0 fnv=0d067cc794c91fc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=764 s=17 bp=44 qp=0 pf=0 fnv=c7d87955adc5f863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=765 s=17 bp=45 qp=0 pf=0 fnv=808d8776cce58323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=766 s=17 bp=46 qp=0 pf=0 fnv=7db6e125160eb34f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=767 s=17 bp=47 qp=0 pf=0 fnv=9672c3972fad8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=768 s=17 bp=48 qp=0 pf=0 fnv=99ca0d594f3d4737 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=769 s=17 bp=49 qp=0 pf=0 fnv=e8fca0793b32efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=770 s=17 bp=50 qp=0 pf=0 fnv=378bc17b2ef7da75 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=771 s=17 bp=51 qp=0 pf=0 fnv=8841152e45d8c103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=772 s=17 bp=52 qp=0 pf=0 fnv=d9281e484a8e774f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=773 s=17 bp=53 qp=0 pf=0 fnv=832697087dd85423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=774 s=17 bp=54 qp=0 pf=0 fnv=9ba59f7a677e7ed3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=775 s=17 bp=55 qp=0 pf=0 fnv=c067ed119f18ef63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=776 s=17 bp=56 qp=0 pf=0 fnv=162f30611c13de2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=777 s=17 bp=57 qp=0 pf=0 fnv=ec65ddb9e32955a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=778 s=17 bp=58 qp=0 pf=0 fnv=965ac5fb6c2e73db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=779 s=17 bp=59 qp=0 pf=0 fnv=3337ed3c95f03c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=780 s=17 bp=60 qp=0 pf=0 fnv=d93fcab7cf4b23b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=781 s=17 bp=61 qp=0 pf=0 fnv=0678c28bad7bc1d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=782 s=17 bp=62 qp=0 pf=0 fnv=e0f4c5e74b0c524b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=783 s=17 bp=63 qp=0 pf=0 fnv=970a39c49899ce17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=784 s=17 bp=64 qp=0 pf=0 fnv=8befbbab558c4ea7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=785 s=17 bp=65 qp=0 pf=0 fnv=21fb1e2367c244b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=786 s=17 bp=66 qp=0 pf=0 fnv=fc222c21004a2b17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=787 s=17 bp=67 qp=0 pf=0 fnv=a6264d262bbc549b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=788 s=17 bp=68 qp=0 pf=0 fnv=260d46625cca106b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=789 s=17 bp=69 qp=0 pf=0 fnv=7142d1bd3896c089 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=790 s=17 bp=70 qp=0 pf=0 fnv=8fa12f02e9a262e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=791 s=17 bp=71 qp=0 pf=0 fnv=a89c5753dcce52b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=792 s=17 bp=72 qp=0 pf=0 fnv=b10dac81a1ed545e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=793 s=17 bp=73 qp=0 pf=0 fnv=c698bda10768c36a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=794 s=17 bp=74 qp=0 pf=0 fnv=5cd1ce85faef7a84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=795 s=17 bp=75 qp=0 pf=0 fnv=a90eb1632480e91e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=796 s=17 bp=76 qp=0 pf=0 fnv=2f212c52ff2604a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=797 s=17 bp=77 qp=0 pf=0 fnv=e5864cd409e9e451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=798 s=17 bp=78 qp=0 pf=0 fnv=b7c5db3ba9c46b88 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=799 s=17 bp=79 qp=0 pf=0 fnv=81cb74b9a6689cc2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=800 s=31 bp=0 qp=0 pf=0 fnv=7e1ffaa9fa85f46b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=801 s=31 bp=1 qp=0 pf=0 fnv=6ed05484a134f777 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=802 s=31 bp=2 qp=0 pf=0 fnv=5f744bbdc0efd796 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=803 s=31 bp=3 qp=0 pf=0 fnv=73b4c648cd02ec5c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=804 s=31 bp=4 qp=0 pf=0 fnv=d15d5bdbd75c23b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=805 s=31 bp=5 qp=0 pf=0 fnv=375c8c6b4cf0c5b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=806 s=31 bp=6 qp=0 pf=0 fnv=1fb8623f5f67df32 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=807 s=31 bp=7 qp=0 pf=0 fnv=77d986535261f257 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=808 s=31 bp=8 qp=0 pf=0 fnv=f83cfb9405bba13d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=809 s=31 bp=9 qp=0 pf=0 fnv=f56a779beb6fef38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=810 s=31 bp=10 qp=0 pf=0 fnv=63c5b16d2a28c3fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=811 s=31 bp=11 qp=0 pf=0 fnv=d2cbef4fdbbefb01 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=812 s=31 bp=12 qp=0 pf=0 fnv=23d5ba998f8cbfab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=813 s=31 bp=13 qp=0 pf=0 fnv=5592cf0122b2ffc4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=814 s=31 bp=14 qp=0 pf=0 fnv=31d2923b34c7da37 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=815 s=31 bp=15 qp=0 pf=0 fnv=574e2777fd04eb04 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=816 s=31 bp=16 qp=0 pf=0 fnv=25049da0c4bfa306 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=817 s=31 bp=17 qp=0 pf=0 fnv=62d8dec742822179 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=818 s=31 bp=18 qp=0 pf=0 fnv=a51857f393718dcd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=819 s=31 bp=19 qp=0 pf=0 fnv=3ba1c2fa7d33de56 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=820 s=31 bp=20 qp=0 pf=0 fnv=0f60f6cd4e245c8a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=821 s=31 bp=21 qp=0 pf=0 fnv=d8e9470c04988d19 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=822 s=31 bp=22 qp=0 pf=0 fnv=d79b493368009966 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=823 s=31 bp=23 qp=0 pf=0 fnv=4f288acc20bb8a66 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=824 s=31 bp=24 qp=0 pf=0 fnv=6d3033062739c4fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=825 s=31 bp=25 qp=0 pf=0 fnv=8792b33a6f4ecefa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=826 s=31 bp=26 qp=0 pf=0 fnv=e4d995f970f3085d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=827 s=31 bp=27 qp=0 pf=0 fnv=7f93db392a26b605 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=828 s=31 bp=28 qp=0 pf=0 fnv=ef1eb731b41d06b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=829 s=31 bp=29 qp=0 pf=0 fnv=b68e4f97f6783ea8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=830 s=31 bp=30 qp=0 pf=0 fnv=05ae48094ce75353 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=831 s=31 bp=31 qp=0 pf=0 fnv=9afccb3ef8fa9ddb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=832 s=31 bp=32 qp=0 pf=0 fnv=5d2f9eb228bf7d1e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=833 s=31 bp=33 qp=0 pf=0 fnv=c801df9733e1a924 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=834 s=31 bp=34 qp=0 pf=0 fnv=410586d1ae05eecf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=835 s=31 bp=35 qp=0 pf=0 fnv=2561c82bc8225de8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=836 s=31 bp=36 qp=0 pf=0 fnv=29fdaf8eec13c7a0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=837 s=31 bp=37 qp=0 pf=0 fnv=6a603e434638c68c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=838 s=31 bp=38 qp=0 pf=0 fnv=7d025c9d0e8f15c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=839 s=31 bp=39 qp=0 pf=0 fnv=24d4b43302dcc4c2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=840 s=31 bp=40 qp=0 pf=0 fnv=d43c7f7696c164b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=841 s=31 bp=41 qp=0 pf=0 fnv=38843e112c0ec75f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=842 s=31 bp=42 qp=0 pf=0 fnv=666107a90607afd0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=843 s=31 bp=43 qp=0 pf=0 fnv=ec60551e26a5d5aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=844 s=31 bp=44 qp=0 pf=0 fnv=d2d22a9590cf8189 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=845 s=31 bp=45 qp=0 pf=0 fnv=785c28f35722590c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=846 s=31 bp=46 qp=0 pf=0 fnv=5ca92c543bf46169 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=847 s=31 bp=47 qp=0 pf=0 fnv=b47947a124144fd7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=848 s=31 bp=48 qp=0 pf=0 fnv=46ba720a5e597588 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=849 s=31 bp=49 qp=0 pf=0 fnv=d324299e5e52a08f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=850 s=31 bp=50 qp=0 pf=0 fnv=8208c7eba76b3587 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=851 s=31 bp=51 qp=0 pf=0 fnv=b0ccb18e7ae7f7a1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=852 s=31 bp=52 qp=0 pf=0 fnv=dbe635ba1e5056ae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=853 s=31 bp=53 qp=0 pf=0 fnv=67d9cfb0f00afa09 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=854 s=31 bp=54 qp=0 pf=0 fnv=5e634089887cd9a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=855 s=31 bp=55 qp=0 pf=0 fnv=29bfff0f79d7deb2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=856 s=31 bp=56 qp=0 pf=0 fnv=36ad4db69cc7e482 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=857 s=31 bp=57 qp=0 pf=0 fnv=22e7509353b90c4f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=858 s=31 bp=58 qp=0 pf=0 fnv=4adf2254375752a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=859 s=31 bp=59 qp=0 pf=0 fnv=590aeed1b5060466 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=860 s=31 bp=60 qp=0 pf=0 fnv=78c91d9c7c414820 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=861 s=31 bp=61 qp=0 pf=0 fnv=5a8b70ace5270846 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=862 s=31 bp=62 qp=0 pf=0 fnv=5bed71240ead42f8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=863 s=31 bp=63 qp=0 pf=0 fnv=adc48e31411f2f85 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=864 s=31 bp=64 qp=0 pf=0 fnv=82687bef2ac0720f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=865 s=31 bp=65 qp=0 pf=0 fnv=0be142ba8778fd6d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=866 s=31 bp=66 qp=0 pf=0 fnv=5bf6e5a7bcfb9fde b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=867 s=31 bp=67 qp=0 pf=0 fnv=4e003c8fc3656e93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=868 s=31 bp=68 qp=0 pf=0 fnv=ac34b7feba872662 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=869 s=31 bp=69 qp=0 pf=0 fnv=50a090ac3f05924e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=870 s=31 bp=70 qp=0 pf=0 fnv=eec0dd0f6ff50951 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=871 s=31 bp=71 qp=0 pf=0 fnv=255893c1180d174e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=872 s=31 bp=72 qp=0 pf=0 fnv=e4b8096e8cfa7311 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=873 s=31 bp=73 qp=0 pf=0 fnv=ad412c7916d65253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=874 s=31 bp=74 qp=0 pf=0 fnv=b32a64a0536ec2d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=875 s=31 bp=75 qp=0 pf=0 fnv=90d5759f2749cf29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=876 s=31 bp=76 qp=0 pf=0 fnv=fad48cbf4f316254 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=877 s=31 bp=77 qp=0 pf=0 fnv=c1987d64305e1a2f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=878 s=31 bp=78 qp=0 pf=0 fnv=2a74345c5ef14fc4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=879 s=31 bp=79 qp=0 pf=0 fnv=f3953543f2a50f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=880 s=32 bp=0 qp=0 pf=0 fnv=de7811c69c3c21ea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=881 s=32 bp=1 qp=0 pf=0 fnv=0e2bd1ec49b2c4dc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=882 s=32 bp=2 qp=0 pf=0 fnv=dc38d331ad52518e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=883 s=32 bp=3 qp=0 pf=0 fnv=8999d142c84b6204 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=884 s=32 bp=4 qp=0 pf=0 fnv=924cf8ef4f440465 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=885 s=32 bp=5 qp=0 pf=0 fnv=4e6afdf477f2abaf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=886 s=32 bp=6 qp=0 pf=0 fnv=f2793a4a035cc8c1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=887 s=32 bp=7 qp=0 pf=0 fnv=78bf2986382c3f5c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=888 s=32 bp=8 qp=0 pf=0 fnv=f8b7050c04119cf8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=889 s=32 bp=9 qp=0 pf=0 fnv=f274ccbe39340cbf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=890 s=32 bp=10 qp=0 pf=0 fnv=ec4ff5e9380743c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=891 s=32 bp=11 qp=0 pf=0 fnv=909435573ad33352 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=892 s=32 bp=12 qp=0 pf=0 fnv=cc20686ce0b449c1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=893 s=32 bp=13 qp=0 pf=0 fnv=7e25cdb3a7f0257a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=894 s=32 bp=14 qp=0 pf=0 fnv=cce7270983cad6f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=895 s=32 bp=15 qp=0 pf=0 fnv=f74c242263c536ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=896 s=32 bp=16 qp=0 pf=0 fnv=a03b287d4a4e0820 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=897 s=32 bp=17 qp=0 pf=0 fnv=3bcd357a743348de b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=898 s=32 bp=18 qp=0 pf=0 fnv=c27a499e8de80428 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=899 s=32 bp=19 qp=0 pf=0 fnv=71e49f1690e793b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=900 s=32 bp=20 qp=0 pf=0 fnv=5bafd66b59c3c25e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=901 s=32 bp=21 qp=0 pf=0 fnv=87fdbc50cce9044a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=902 s=32 bp=22 qp=0 pf=0 fnv=ea48d5077cd8834e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=903 s=32 bp=23 qp=0 pf=0 fnv=171cb86c7272f265 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=904 s=32 bp=24 qp=0 pf=0 fnv=22845e964f76ff70 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=905 s=32 bp=25 qp=0 pf=0 fnv=f470314759182897 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=906 s=32 bp=26 qp=0 pf=0 fnv=bb371b5051a04894 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=907 s=32 bp=27 qp=0 pf=0 fnv=d7d45b93e2a9534b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=908 s=32 bp=28 qp=0 pf=0 fnv=ede0a929902b8048 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=909 s=32 bp=29 qp=0 pf=0 fnv=d9432cdaa342d25d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=910 s=32 bp=30 qp=0 pf=0 fnv=381a442d85a559f4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=911 s=32 bp=31 qp=0 pf=0 fnv=a951fe6b96af1ca6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=912 s=32 bp=32 qp=0 pf=0 fnv=c044e4ed917b7446 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=913 s=32 bp=33 qp=0 pf=0 fnv=69d6aa65eb419d65 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=914 s=32 bp=34 qp=0 pf=0 fnv=e87e4260b103a625 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=915 s=32 bp=35 qp=0 pf=0 fnv=4a92b77325e70e77 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=916 s=32 bp=36 qp=0 pf=0 fnv=ec7e4ecdb5880fee b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=917 s=32 bp=37 qp=0 pf=0 fnv=d80eabffc1389527 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=918 s=32 bp=38 qp=0 pf=0 fnv=685d300f78da0b71 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=919 s=32 bp=39 qp=0 pf=0 fnv=2457a950723e015c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=920 s=32 bp=40 qp=0 pf=0 fnv=81323f4008b8e1dc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=921 s=32 bp=41 qp=0 pf=0 fnv=dcc4dc60c66fe9df b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=922 s=32 bp=42 qp=0 pf=0 fnv=f94e514364bb988f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=923 s=32 bp=43 qp=0 pf=0 fnv=143dfce47d4317b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=924 s=32 bp=44 qp=0 pf=0 fnv=12d471d3abd94c8a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=925 s=32 bp=45 qp=0 pf=0 fnv=30027af1e9eb03d9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=926 s=32 bp=46 qp=0 pf=0 fnv=54c66c7d2186ddb1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=927 s=32 bp=47 qp=0 pf=0 fnv=7d9ac81da58f6ffd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=928 s=32 bp=48 qp=0 pf=0 fnv=0eade823ac2ef258 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=929 s=32 bp=49 qp=0 pf=0 fnv=db0cda801a955495 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=930 s=32 bp=50 qp=0 pf=0 fnv=35459e052ff49774 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=931 s=32 bp=51 qp=0 pf=0 fnv=5edbfdee631c9e02 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=932 s=32 bp=52 qp=0 pf=0 fnv=01678470dbb8269e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=933 s=32 bp=53 qp=0 pf=0 fnv=c24c28b684615f7a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=934 s=32 bp=54 qp=0 pf=0 fnv=428efdd788c25731 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=935 s=32 bp=55 qp=0 pf=0 fnv=70a705866680156b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=936 s=32 bp=56 qp=0 pf=0 fnv=bb7407a48cf013f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=937 s=32 bp=57 qp=0 pf=0 fnv=6be45a1b2847f9e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=938 s=32 bp=58 qp=0 pf=0 fnv=6196b284141cdac9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=939 s=32 bp=59 qp=0 pf=0 fnv=8c8e90faced113fa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=940 s=32 bp=60 qp=0 pf=0 fnv=0bb9d573936e46aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=941 s=32 bp=61 qp=0 pf=0 fnv=7b39526a362c54db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=942 s=32 bp=62 qp=0 pf=0 fnv=2fc4772136acca80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=943 s=32 bp=63 qp=0 pf=0 fnv=e4cc91db33d08d76 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=944 s=32 bp=64 qp=0 pf=0 fnv=e2b8a87bad8da044 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=945 s=32 bp=65 qp=0 pf=0 fnv=dc8f9b19ef9b8b73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=946 s=32 bp=66 qp=0 pf=0 fnv=10d6af59250dd7ed b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=947 s=32 bp=67 qp=0 pf=0 fnv=b45f346478bb405a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=948 s=32 bp=68 qp=0 pf=0 fnv=460270572b6fde9e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=949 s=32 bp=69 qp=0 pf=0 fnv=7bf6633f256bc5a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=950 s=32 bp=70 qp=0 pf=0 fnv=03139a75d2c4d6d4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=951 s=32 bp=71 qp=0 pf=0 fnv=0c2c773eaa8cd955 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=952 s=32 bp=72 qp=0 pf=0 fnv=0a2329c0185a195d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=953 s=32 bp=73 qp=0 pf=0 fnv=cd5cbd3366c413ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=954 s=32 bp=74 qp=0 pf=0 fnv=3eba31d58f1a6259 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=955 s=32 bp=75 qp=0 pf=0 fnv=10c164e9c507dd21 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=956 s=32 bp=76 qp=0 pf=0 fnv=6bf43d3e01d25fd1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=957 s=32 bp=77 qp=0 pf=0 fnv=a7c663f2ec960e4c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=958 s=32 bp=78 qp=0 pf=0 fnv=a3dc1d5e924352e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=959 s=32 bp=79 qp=0 pf=0 fnv=145e161ff050876a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=960 s=33 bp=0 qp=0 pf=0 fnv=d1b69da5e587f550 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=961 s=33 bp=1 qp=0 pf=0 fnv=133696dad3232bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=962 s=33 bp=2 qp=0 pf=0 fnv=6441e795a02973c8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=963 s=33 bp=3 qp=0 pf=0 fnv=e25694f9d6d8c649 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=964 s=33 bp=4 qp=0 pf=0 fnv=a32a5881dd9dbd6e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=965 s=33 bp=5 qp=0 pf=0 fnv=7e6e42d31f253ce8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=966 s=33 bp=6 qp=0 pf=0 fnv=d4a6177e2c90b5d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=967 s=33 bp=7 qp=0 pf=0 fnv=ef197b4119e8ff73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=968 s=33 bp=8 qp=0 pf=0 fnv=994aa03d4642e09d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=969 s=33 bp=9 qp=0 pf=0 fnv=515a64bbb7c7bf66 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=970 s=33 bp=10 qp=0 pf=0 fnv=5c75584220bf70e0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=971 s=33 bp=11 qp=0 pf=0 fnv=92b71d04aabbf723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=972 s=33 bp=12 qp=0 pf=0 fnv=9bc495bd85812ef4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=973 s=33 bp=13 qp=0 pf=0 fnv=464ac895fa54e38f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=974 s=33 bp=14 qp=0 pf=0 fnv=274d62ac00ead178 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=975 s=33 bp=15 qp=0 pf=0 fnv=242d46ed9c4ff6f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=976 s=33 bp=16 qp=0 pf=0 fnv=dace15fc4441e2ae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=977 s=33 bp=17 qp=0 pf=0 fnv=b6d697f906f96e4b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=978 s=33 bp=18 qp=0 pf=0 fnv=9c313a12dea2c43c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=979 s=33 bp=19 qp=0 pf=0 fnv=e2c444e4d1a95931 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=980 s=33 bp=20 qp=0 pf=0 fnv=4ab9d46b25adfed9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=981 s=33 bp=21 qp=0 pf=0 fnv=9ee510c6a8e44449 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=982 s=33 bp=22 qp=0 pf=0 fnv=ae6009087be67828 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=983 s=33 bp=23 qp=0 pf=0 fnv=dfb0ba9393b0f023 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=984 s=33 bp=24 qp=0 pf=0 fnv=6e36197f382bba26 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=985 s=33 bp=25 qp=0 pf=0 fnv=6b90080d390ce530 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=986 s=33 bp=26 qp=0 pf=0 fnv=335f1424d29eec76 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=987 s=33 bp=27 qp=0 pf=0 fnv=afc04a861ca4c866 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=988 s=33 bp=28 qp=0 pf=0 fnv=ea844db9587b8281 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=989 s=33 bp=29 qp=0 pf=0 fnv=8b5a786a7d6ebe7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=990 s=33 bp=30 qp=0 pf=0 fnv=07143aa312d6d941 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=991 s=33 bp=31 qp=0 pf=0 fnv=f6e361213263e993 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=992 s=33 bp=32 qp=0 pf=0 fnv=041d0bdd8dedc0bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=993 s=33 bp=33 qp=0 pf=0 fnv=abb870779e63e13d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=994 s=33 bp=34 qp=0 pf=0 fnv=d62d1d5178e464ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=995 s=33 bp=35 qp=0 pf=0 fnv=90fa636356ec7fe4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=996 s=33 bp=36 qp=0 pf=0 fnv=9b2bb03c6f0ed254 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=997 s=33 bp=37 qp=0 pf=0 fnv=667c42424df92864 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=998 s=33 bp=38 qp=0 pf=0 fnv=3286d57bdc49d57e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=999 s=33 bp=39 qp=0 pf=0 fnv=f81d16b2db3bb3a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1000 s=33 bp=40 qp=0 pf=0 fnv=15f3c05804109703 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1001 s=33 bp=41 qp=0 pf=0 fnv=f50ee307aefe1ca6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1002 s=33 bp=42 qp=0 pf=0 fnv=7a8938770298046a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1003 s=33 bp=43 qp=0 pf=0 fnv=3e4a17bf71f5f37a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1004 s=33 bp=44 qp=0 pf=0 fnv=e2912c2c3ac2839d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1005 s=33 bp=45 qp=0 pf=0 fnv=5de601d31b9fbca4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1006 s=33 bp=46 qp=0 pf=0 fnv=3e7854838cde5b46 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1007 s=33 bp=47 qp=0 pf=0 fnv=ab85075c7e1a1e29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1008 s=33 bp=48 qp=0 pf=0 fnv=484ca0a366b2e53b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1009 s=33 bp=49 qp=0 pf=0 fnv=19f06d4c9087b155 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1010 s=33 bp=50 qp=0 pf=0 fnv=a7b025a2f59f42c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1011 s=33 bp=51 qp=0 pf=0 fnv=df047a769eb1efb1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1012 s=33 bp=52 qp=0 pf=0 fnv=9a1af2d10302ed7c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1013 s=33 bp=53 qp=0 pf=0 fnv=d1304190463b4833 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1014 s=33 bp=54 qp=0 pf=0 fnv=52e5b6c1e95ccefb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1015 s=33 bp=55 qp=0 pf=0 fnv=0b8830ac037a8a7d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1016 s=33 bp=56 qp=0 pf=0 fnv=8bfc0030638ad789 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1017 s=33 bp=57 qp=0 pf=0 fnv=a1ffb7597e27fb03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1018 s=33 bp=58 qp=0 pf=0 fnv=c35ca563619f1cb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1019 s=33 bp=59 qp=0 pf=0 fnv=719db5b3fa593a9f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1020 s=33 bp=60 qp=0 pf=0 fnv=019287be86117452 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1021 s=33 bp=61 qp=0 pf=0 fnv=54ed118b92d055f1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1022 s=33 bp=62 qp=0 pf=0 fnv=74222501a15e07e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1023 s=33 bp=63 qp=0 pf=0 fnv=b2959d3579ca8260 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1024 s=33 bp=64 qp=0 pf=0 fnv=c139aceb16d9dace b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1025 s=33 bp=65 qp=0 pf=0 fnv=fd8496f99669a58f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1026 s=33 bp=66 qp=0 pf=0 fnv=87b3a4393c47ee7c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1027 s=33 bp=67 qp=0 pf=0 fnv=731559c6666f49d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1028 s=33 bp=68 qp=0 pf=0 fnv=0ebb3fc746fda3c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1029 s=33 bp=69 qp=0 pf=0 fnv=b3f8ebbb9320b0e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1030 s=33 bp=70 qp=0 pf=0 fnv=cc1bd96c513aedaf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1031 s=33 bp=71 qp=0 pf=0 fnv=03cb41c739d69d44 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1032 s=33 bp=72 qp=0 pf=0 fnv=b171a6cd83bbb644 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1033 s=33 bp=73 qp=0 pf=0 fnv=ff9a269c32591e67 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1034 s=33 bp=74 qp=0 pf=0 fnv=c9c25162efba2e89 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1035 s=33 bp=75 qp=0 pf=0 fnv=5a5edb7ecff3730c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1036 s=33 bp=76 qp=0 pf=0 fnv=d776564764927783 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1037 s=33 bp=77 qp=0 pf=0 fnv=85e4cb5d6b3fe146 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1038 s=33 bp=78 qp=0 pf=0 fnv=b5466f5b663f75f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1039 s=33 bp=79 qp=0 pf=0 fnv=49bf2704a67240f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1040 s=64 bp=0 qp=0 pf=0 fnv=4f7fc978287c25e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1041 s=64 bp=1 qp=0 pf=0 fnv=3afcd880db109067 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1042 s=64 bp=2 qp=0 pf=0 fnv=65d5e95a2b7d2649 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1043 s=64 bp=3 qp=0 pf=0 fnv=827dfa20e1e15f2c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1044 s=64 bp=4 qp=0 pf=0 fnv=80e10118fe350146 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1045 s=64 bp=5 qp=0 pf=0 fnv=0a6cc1548e6e416a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1046 s=64 bp=6 qp=0 pf=0 fnv=8e58b65a0324cf66 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1047 s=64 bp=7 qp=0 pf=0 fnv=c635551b74703c1f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1048 s=64 bp=8 qp=0 pf=0 fnv=b03f8e8ec3e32d6f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1049 s=64 bp=9 qp=0 pf=0 fnv=4df5761111138af8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1050 s=64 bp=10 qp=0 pf=0 fnv=09cbde5439cb19c2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1051 s=64 bp=11 qp=0 pf=0 fnv=165cf050fd07c885 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1052 s=64 bp=12 qp=0 pf=0 fnv=f44b5dc3092c3d84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1053 s=64 bp=13 qp=0 pf=0 fnv=050f0325381ec708 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1054 s=64 bp=14 qp=0 pf=0 fnv=5fbaaa7887d89907 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1055 s=64 bp=15 qp=0 pf=0 fnv=b197c4c182573414 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1056 s=64 bp=16 qp=0 pf=0 fnv=69aaf6aff2c3e800 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1057 s=64 bp=17 qp=0 pf=0 fnv=1b41059cdf956bd7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1058 s=64 bp=18 qp=0 pf=0 fnv=9b88e9986d5b5846 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1059 s=64 bp=19 qp=0 pf=0 fnv=b9ff7212a3315cb0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1060 s=64 bp=20 qp=0 pf=0 fnv=75b4486cd755ebdc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1061 s=64 bp=21 qp=0 pf=0 fnv=9c4588a5df4880bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1062 s=64 bp=22 qp=0 pf=0 fnv=42ec28ed8d1f4d1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1063 s=64 bp=23 qp=0 pf=0 fnv=c3868a6483a113cf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1064 s=64 bp=24 qp=0 pf=0 fnv=f018b313f4a19b8d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1065 s=64 bp=25 qp=0 pf=0 fnv=ffbe07e933142772 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1066 s=64 bp=26 qp=0 pf=0 fnv=4e43b5cee19f8566 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1067 s=64 bp=27 qp=0 pf=0 fnv=eb7611d743a82330 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1068 s=64 bp=28 qp=0 pf=0 fnv=e59084caec889b84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1069 s=64 bp=29 qp=0 pf=0 fnv=dd5098e4b0649ddc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1070 s=64 bp=30 qp=0 pf=0 fnv=34c1b9c6f23c9328 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1071 s=64 bp=31 qp=0 pf=0 fnv=5e46289cc783c2b9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1072 s=64 bp=32 qp=0 pf=0 fnv=1a3827eacf6fa9b0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1073 s=64 bp=33 qp=0 pf=0 fnv=869ed6742cfc86cc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1074 s=64 bp=34 qp=0 pf=0 fnv=42dd64bdc5821902 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1075 s=64 bp=35 qp=0 pf=0 fnv=244b6a57017cd955 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1076 s=64 bp=36 qp=0 pf=0 fnv=84c4eadd4447c98b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1077 s=64 bp=37 qp=0 pf=0 fnv=d4298aca6f9cf69f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1078 s=64 bp=38 qp=0 pf=0 fnv=496df97779dfdb6f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1079 s=64 bp=39 qp=0 pf=0 fnv=87a0e022dce968e0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1080 s=64 bp=40 qp=0 pf=0 fnv=c7a8567ff407ec42 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1081 s=64 bp=41 qp=0 pf=0 fnv=333db9493f41a980 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1082 s=64 bp=42 qp=0 pf=0 fnv=9e103d7242a4a1d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1083 s=64 bp=43 qp=0 pf=0 fnv=a1eaed8bdd83a9fc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1084 s=64 bp=44 qp=0 pf=0 fnv=767d0e92b27b22b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1085 s=64 bp=45 qp=0 pf=0 fnv=407aae752760ca77 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1086 s=64 bp=46 qp=0 pf=0 fnv=4bd0d937bb5df87d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1087 s=64 bp=47 qp=0 pf=0 fnv=73731f8fc0fdd256 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1088 s=64 bp=48 qp=0 pf=0 fnv=db68f98af47c0757 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1089 s=64 bp=49 qp=0 pf=0 fnv=507eec112ef3e5fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1090 s=64 bp=50 qp=0 pf=0 fnv=bdbc3e011775888d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1091 s=64 bp=51 qp=0 pf=0 fnv=00fd5aceb87bdfd2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1092 s=64 bp=52 qp=0 pf=0 fnv=41d593df0123d904 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1093 s=64 bp=53 qp=0 pf=0 fnv=c3d23d8f03fd2cd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1094 s=64 bp=54 qp=0 pf=0 fnv=0a3969dc96d267ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1095 s=64 bp=55 qp=0 pf=0 fnv=50d0430c6b7f84d4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1096 s=64 bp=56 qp=0 pf=0 fnv=d45475b7dbd7407b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1097 s=64 bp=57 qp=0 pf=0 fnv=a4a34db2590aecf8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1098 s=64 bp=58 qp=0 pf=0 fnv=beeac5333dc1a9ca b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1099 s=64 bp=59 qp=0 pf=0 fnv=68e7eda82da205d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1100 s=64 bp=60 qp=0 pf=0 fnv=c0ac7c2f50a859cc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1101 s=64 bp=61 qp=0 pf=0 fnv=54b32296cfcbdd45 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1102 s=64 bp=62 qp=0 pf=0 fnv=87e608c4d912fc08 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1103 s=64 bp=63 qp=0 pf=0 fnv=b0f0991bca9f5685 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1104 s=64 bp=64 qp=0 pf=0 fnv=636cdd6d9767a69f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1105 s=64 bp=65 qp=0 pf=0 fnv=ca57794b2712b0fa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1106 s=64 bp=66 qp=0 pf=0 fnv=2a3e35262d36edd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1107 s=64 bp=67 qp=0 pf=0 fnv=fb10634c3b0036bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1108 s=64 bp=68 qp=0 pf=0 fnv=28126d22399a8099 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1109 s=64 bp=69 qp=0 pf=0 fnv=56dee8e2b5c6ba71 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1110 s=64 bp=70 qp=0 pf=0 fnv=e2e5e2ed28ea951f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1111 s=64 bp=71 qp=0 pf=0 fnv=d9b9c9f6314a6e5e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1112 s=64 bp=72 qp=0 pf=0 fnv=881969dad35df5cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1113 s=64 bp=73 qp=0 pf=0 fnv=eadf5466ab956886 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1114 s=64 bp=74 qp=0 pf=0 fnv=9b8d7098e9309d4a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1115 s=64 bp=75 qp=0 pf=0 fnv=fccb51d7104e81ce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1116 s=64 bp=76 qp=0 pf=0 fnv=63516b87a5ace383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1117 s=64 bp=77 qp=0 pf=0 fnv=5f0ffdfd156380c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1118 s=64 bp=78 qp=0 pf=0 fnv=b9156a3377be5e84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1119 s=64 bp=79 qp=0 pf=0 fnv=d0effc351a04e701 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1120 s=127 bp=0 qp=0 pf=0 fnv=3856ce94642af951 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1121 s=127 bp=1 qp=0 pf=0 fnv=2dca7a51a50000de b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1122 s=127 bp=2 qp=0 pf=0 fnv=5348c9a6099f4c65 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1123 s=127 bp=3 qp=0 pf=0 fnv=a28bc66329eb2ac2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1124 s=127 bp=4 qp=0 pf=0 fnv=8148076f9cfd7d30 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1125 s=127 bp=5 qp=0 pf=0 fnv=001d18a985522faf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1126 s=127 bp=6 qp=0 pf=0 fnv=2514a3675932a4a0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1127 s=127 bp=7 qp=0 pf=0 fnv=c093b895e12eccb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1128 s=127 bp=8 qp=0 pf=0 fnv=f18cf4bd3a5d3992 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1129 s=127 bp=9 qp=0 pf=0 fnv=d607f9a8d5c87430 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1130 s=127 bp=10 qp=0 pf=0 fnv=ad82edd3af6d31e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1131 s=127 bp=11 qp=0 pf=0 fnv=913b947ccd402512 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1132 s=127 bp=12 qp=0 pf=0 fnv=811ab8710e35a9e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1133 s=127 bp=13 qp=0 pf=0 fnv=6f857bbb918b2229 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1134 s=127 bp=14 qp=0 pf=0 fnv=44422854b4451bac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1135 s=127 bp=15 qp=0 pf=0 fnv=1b2c9354378ca8b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1136 s=127 bp=16 qp=0 pf=0 fnv=56db15824f32927a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1137 s=127 bp=17 qp=0 pf=0 fnv=c3c89990894f089c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1138 s=127 bp=18 qp=0 pf=0 fnv=03142640c025c4a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1139 s=127 bp=19 qp=0 pf=0 fnv=ee30701a5ea61798 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1140 s=127 bp=20 qp=0 pf=0 fnv=6397773bd527b0f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1141 s=127 bp=21 qp=0 pf=0 fnv=d580ed4d7cff5d5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1142 s=127 bp=22 qp=0 pf=0 fnv=31e18af042b84488 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1143 s=127 bp=23 qp=0 pf=0 fnv=f04e875ad4efa99a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1144 s=127 bp=24 qp=0 pf=0 fnv=3752b093a389682c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1145 s=127 bp=25 qp=0 pf=0 fnv=52fed65691f342d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1146 s=127 bp=26 qp=0 pf=0 fnv=cac57bb3d982b364 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1147 s=127 bp=27 qp=0 pf=0 fnv=989d0b967a98a34f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1148 s=127 bp=28 qp=0 pf=0 fnv=8cd8dff8982bd3a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1149 s=127 bp=29 qp=0 pf=0 fnv=e92af77fac7e1547 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1150 s=127 bp=30 qp=0 pf=0 fnv=9a1d00cf4f6fd940 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1151 s=127 bp=31 qp=0 pf=0 fnv=6fe1c2a306c3def7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1152 s=127 bp=32 qp=0 pf=0 fnv=fc37fb56374ff41c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1153 s=127 bp=33 qp=0 pf=0 fnv=0b6de41eb2889762 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1154 s=127 bp=34 qp=0 pf=0 fnv=73be489b266016e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1155 s=127 bp=35 qp=0 pf=0 fnv=a0296f668275f04c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1156 s=127 bp=36 qp=0 pf=0 fnv=7b77ee9146f24348 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1157 s=127 bp=37 qp=0 pf=0 fnv=db86518bbab65d16 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1158 s=127 bp=38 qp=0 pf=0 fnv=d9fe9404c2435c94 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1159 s=127 bp=39 qp=0 pf=0 fnv=838298110759ec9f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1160 s=127 bp=40 qp=0 pf=0 fnv=b4be847e7007de4a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1161 s=127 bp=41 qp=0 pf=0 fnv=0e481db99eaeae51 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1162 s=127 bp=42 qp=0 pf=0 fnv=c91a3bfd5cef6f15 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1163 s=127 bp=43 qp=0 pf=0 fnv=86c69e39e7e1482d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1164 s=127 bp=44 qp=0 pf=0 fnv=643ead51cc5076e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1165 s=127 bp=45 qp=0 pf=0 fnv=11f99d8e75c2ed76 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1166 s=127 bp=46 qp=0 pf=0 fnv=fba78b7d49947c76 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1167 s=127 bp=47 qp=0 pf=0 fnv=476b5e36af8e345e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1168 s=127 bp=48 qp=0 pf=0 fnv=f5a77606e669d24d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1169 s=127 bp=49 qp=0 pf=0 fnv=728bdcb40b1184b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1170 s=127 bp=50 qp=0 pf=0 fnv=a609365d8103f0ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1171 s=127 bp=51 qp=0 pf=0 fnv=62b7f13f61fd57ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1172 s=127 bp=52 qp=0 pf=0 fnv=8b4faf6401e0b0d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1173 s=127 bp=53 qp=0 pf=0 fnv=e08152068e4a8876 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1174 s=127 bp=54 qp=0 pf=0 fnv=bc3ba7858345d994 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1175 s=127 bp=55 qp=0 pf=0 fnv=1a037e4d1622243c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1176 s=127 bp=56 qp=0 pf=0 fnv=46e3a86a326d83f4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1177 s=127 bp=57 qp=0 pf=0 fnv=63af825f58d0a596 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1178 s=127 bp=58 qp=0 pf=0 fnv=897e79c55324cffb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1179 s=127 bp=59 qp=0 pf=0 fnv=657f4221da050b6e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1180 s=127 bp=60 qp=0 pf=0 fnv=dbf1dab2016790f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1181 s=127 bp=61 qp=0 pf=0 fnv=d4d2154596a36ad9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1182 s=127 bp=62 qp=0 pf=0 fnv=05de9fb68c768e88 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1183 s=127 bp=63 qp=0 pf=0 fnv=44d31e7d457e1e4a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1184 s=127 bp=64 qp=0 pf=0 fnv=c918764737cc7825 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1185 s=127 bp=65 qp=0 pf=0 fnv=47994217905832a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1186 s=127 bp=66 qp=0 pf=0 fnv=917afb72a5423ec4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1187 s=127 bp=67 qp=0 pf=0 fnv=e29227dc06a5442c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1188 s=127 bp=68 qp=0 pf=0 fnv=615a29ccdc1b98d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1189 s=127 bp=69 qp=0 pf=0 fnv=20a364e5cd22c51b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1190 s=127 bp=70 qp=0 pf=0 fnv=53193b2629718c4a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1191 s=127 bp=71 qp=0 pf=0 fnv=b9cf255a074b99b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1192 s=127 bp=72 qp=0 pf=0 fnv=e045566af27a02b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1193 s=127 bp=73 qp=0 pf=0 fnv=5858d8b525d0c97a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1194 s=127 bp=74 qp=0 pf=0 fnv=71ae3a6fee9bae1a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1195 s=127 bp=75 qp=0 pf=0 fnv=704426e5e75d9715 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1196 s=127 bp=76 qp=0 pf=0 fnv=b0e2542d0ab4648f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1197 s=127 bp=77 qp=0 pf=0 fnv=049af63bf2422ae9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1198 s=127 bp=78 qp=0 pf=0 fnv=cdec9499bcfc55a7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1199 s=127 bp=79 qp=0 pf=0 fnv=9e576b0f5f9b6ea8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1200 s=128 bp=0 qp=0 pf=0 fnv=b7717f2644f557fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1201 s=128 bp=1 qp=0 pf=0 fnv=2a1bb2793babbc98 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1202 s=128 bp=2 qp=0 pf=0 fnv=4a494ba871ea8741 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1203 s=128 bp=3 qp=0 pf=0 fnv=468369e7ac346c3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1204 s=128 bp=4 qp=0 pf=0 fnv=33baf45067252ab5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1205 s=128 bp=5 qp=0 pf=0 fnv=ad5dd31891f1fa29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1206 s=128 bp=6 qp=0 pf=0 fnv=9beef231648e446b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1207 s=128 bp=7 qp=0 pf=0 fnv=09389a5fe8018153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1208 s=128 bp=8 qp=0 pf=0 fnv=c8551e85d55a96ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1209 s=128 bp=9 qp=0 pf=0 fnv=2a4125f94573b364 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1210 s=128 bp=10 qp=0 pf=0 fnv=3f489680e155ad73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1211 s=128 bp=11 qp=0 pf=0 fnv=a371cde9c5065c38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1212 s=128 bp=12 qp=0 pf=0 fnv=f67e1c5d85cee524 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1213 s=128 bp=13 qp=0 pf=0 fnv=3e1bd4248bb2d7eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1214 s=128 bp=14 qp=0 pf=0 fnv=eeb0cce4fa132973 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1215 s=128 bp=15 qp=0 pf=0 fnv=8490098f018ad651 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1216 s=128 bp=16 qp=0 pf=0 fnv=a6b3be4f8ae7ffb5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1217 s=128 bp=17 qp=0 pf=0 fnv=2727d7bb6ed0af50 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1218 s=128 bp=18 qp=0 pf=0 fnv=780feb061de67b1c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1219 s=128 bp=19 qp=0 pf=0 fnv=ddd857a8d7627e9a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1220 s=128 bp=20 qp=0 pf=0 fnv=77925de6b31ea1a0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1221 s=128 bp=21 qp=0 pf=0 fnv=53cfa76f07fb760d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1222 s=128 bp=22 qp=0 pf=0 fnv=72376b02834fd242 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1223 s=128 bp=23 qp=0 pf=0 fnv=4c90eb6174facca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1224 s=128 bp=24 qp=0 pf=0 fnv=af4a0871552e34ce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1225 s=128 bp=25 qp=0 pf=0 fnv=c4d87de4fd57ecbb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1226 s=128 bp=26 qp=0 pf=0 fnv=ea5cf3f73fde0528 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1227 s=128 bp=27 qp=0 pf=0 fnv=6c24148245e3a19d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1228 s=128 bp=28 qp=0 pf=0 fnv=0816be632e8dc38e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1229 s=128 bp=29 qp=0 pf=0 fnv=5c2c693ab670bc28 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1230 s=128 bp=30 qp=0 pf=0 fnv=33e991c8b485a2c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1231 s=128 bp=31 qp=0 pf=0 fnv=d2ed8355f2b30b95 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1232 s=128 bp=32 qp=0 pf=0 fnv=2c0bb1e17b7f3377 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1233 s=128 bp=33 qp=0 pf=0 fnv=23f3f47e21117246 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1234 s=128 bp=34 qp=0 pf=0 fnv=fe94bafe5b840360 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1235 s=128 bp=35 qp=0 pf=0 fnv=43bfa97abc6e8e83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1236 s=128 bp=36 qp=0 pf=0 fnv=a85609c998f938c8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1237 s=128 bp=37 qp=0 pf=0 fnv=26dea3a0d2fdf435 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1238 s=128 bp=38 qp=0 pf=0 fnv=64084285f29697d9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1239 s=128 bp=39 qp=0 pf=0 fnv=12e4fea926eb9bd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1240 s=128 bp=40 qp=0 pf=0 fnv=a364c4d67c0f17f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1241 s=128 bp=41 qp=0 pf=0 fnv=4669448d7a958148 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1242 s=128 bp=42 qp=0 pf=0 fnv=153bbe4968f5b7c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1243 s=128 bp=43 qp=0 pf=0 fnv=b11eaa0fe71dbbdd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1244 s=128 bp=44 qp=0 pf=0 fnv=e92cac19a4baa3f4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1245 s=128 bp=45 qp=0 pf=0 fnv=2b82dfd104d2a105 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1246 s=128 bp=46 qp=0 pf=0 fnv=bb6d6ab2ab76179e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1247 s=128 bp=47 qp=0 pf=0 fnv=9366a61326a9b062 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1248 s=128 bp=48 qp=0 pf=0 fnv=03eff142e2c89db7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1249 s=128 bp=49 qp=0 pf=0 fnv=55aa3c43970c99fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1250 s=128 bp=50 qp=0 pf=0 fnv=34e4e2a840721ab4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1251 s=128 bp=51 qp=0 pf=0 fnv=6d90a23745fa5044 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1252 s=128 bp=52 qp=0 pf=0 fnv=3e96e5e05be1eaef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1253 s=128 bp=53 qp=0 pf=0 fnv=c6a7e0f1db395390 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1254 s=128 bp=54 qp=0 pf=0 fnv=09c250d4374ce7f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1255 s=128 bp=55 qp=0 pf=0 fnv=22d67c5b26dc3e17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1256 s=128 bp=56 qp=0 pf=0 fnv=42df79df0bbdf7e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1257 s=128 bp=57 qp=0 pf=0 fnv=582b9440c6b9edbf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1258 s=128 bp=58 qp=0 pf=0 fnv=d88353848dba3ee2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1259 s=128 bp=59 qp=0 pf=0 fnv=9b0d473f683fd8f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1260 s=128 bp=60 qp=0 pf=0 fnv=07a9ec4380ca033a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1261 s=128 bp=61 qp=0 pf=0 fnv=5a0c06cb4c7072ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1262 s=128 bp=62 qp=0 pf=0 fnv=2ae72ffed6aba436 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1263 s=128 bp=63 qp=0 pf=0 fnv=f46dcde86e01187a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1264 s=128 bp=64 qp=0 pf=0 fnv=7bf497ec79d52163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1265 s=128 bp=65 qp=0 pf=0 fnv=5ab8b41bedf92ebf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1266 s=128 bp=66 qp=0 pf=0 fnv=f08bd9afb67b5abc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1267 s=128 bp=67 qp=0 pf=0 fnv=150fcb10b940c733 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1268 s=128 bp=68 qp=0 pf=0 fnv=98dafea22ea35116 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1269 s=128 bp=69 qp=0 pf=0 fnv=da36723bf81487b5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1270 s=128 bp=70 qp=0 pf=0 fnv=928300474241b09e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1271 s=128 bp=71 qp=0 pf=0 fnv=62803cb460a6f6d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1272 s=128 bp=72 qp=0 pf=0 fnv=401b12e9044a23f1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1273 s=128 bp=73 qp=0 pf=0 fnv=7ad04a5bcc3253b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1274 s=128 bp=74 qp=0 pf=0 fnv=4c81f2630b96878d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1275 s=128 bp=75 qp=0 pf=0 fnv=32c546b4cf6e4a29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1276 s=128 bp=76 qp=0 pf=0 fnv=17838300bcfbb573 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1277 s=128 bp=77 qp=0 pf=0 fnv=0ef70d08587ccb6c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1278 s=128 bp=78 qp=0 pf=0 fnv=804d812e0d04166d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1279 s=128 bp=79 qp=0 pf=0 fnv=5c1311a98e7c076e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1280 s=129 bp=0 qp=0 pf=0 fnv=2f0b57114787c9b9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1281 s=129 bp=1 qp=0 pf=0 fnv=7b2cd449756fca93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1282 s=129 bp=2 qp=0 pf=0 fnv=ff7bdddf2ce01508 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1283 s=129 bp=3 qp=0 pf=0 fnv=6d6bcfe5e7b5c876 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1284 s=129 bp=4 qp=0 pf=0 fnv=472ad732015dbf0f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1285 s=129 bp=5 qp=0 pf=0 fnv=f6ae032f5444e981 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1286 s=129 bp=6 qp=0 pf=0 fnv=7dd08fe0dc3b1e40 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1287 s=129 bp=7 qp=0 pf=0 fnv=1de3cd632f5874ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1288 s=129 bp=8 qp=0 pf=0 fnv=1324e9da2e0941ec b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1289 s=129 bp=9 qp=0 pf=0 fnv=40b898cf31ebfda0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1290 s=129 bp=10 qp=0 pf=0 fnv=4f2be470e55da4d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1291 s=129 bp=11 qp=0 pf=0 fnv=37c6ad94eca92eb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1292 s=129 bp=12 qp=0 pf=0 fnv=3e51f1018a0e3255 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1293 s=129 bp=13 qp=0 pf=0 fnv=32dbb2a491560598 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1294 s=129 bp=14 qp=0 pf=0 fnv=ddb550135e54d08d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1295 s=129 bp=15 qp=0 pf=0 fnv=805f9fe44fc45552 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1296 s=129 bp=16 qp=0 pf=0 fnv=d71de4e45ef756e1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1297 s=129 bp=17 qp=0 pf=0 fnv=c5aa876f17d8eb56 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1298 s=129 bp=18 qp=0 pf=0 fnv=69f6b86e1abb01a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1299 s=129 bp=19 qp=0 pf=0 fnv=935b6cb42e06737e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1300 s=129 bp=20 qp=0 pf=0 fnv=1995a62775fa4a7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1301 s=129 bp=21 qp=0 pf=0 fnv=2f4eb2f84e394958 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1302 s=129 bp=22 qp=0 pf=0 fnv=1a11d14456b5f663 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1303 s=129 bp=23 qp=0 pf=0 fnv=2ee035ae4b87aa3f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1304 s=129 bp=24 qp=0 pf=0 fnv=9b711d2dba2c0116 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1305 s=129 bp=25 qp=0 pf=0 fnv=ba82c2ab22e3484e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1306 s=129 bp=26 qp=0 pf=0 fnv=d44a331a8695c606 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1307 s=129 bp=27 qp=0 pf=0 fnv=e133421b7cdbdef5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1308 s=129 bp=28 qp=0 pf=0 fnv=ac9a172923db01dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1309 s=129 bp=29 qp=0 pf=0 fnv=52f0938fe9d5b821 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1310 s=129 bp=30 qp=0 pf=0 fnv=23938e761d388d88 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1311 s=129 bp=31 qp=0 pf=0 fnv=7cf91d6b705e7929 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1312 s=129 bp=32 qp=0 pf=0 fnv=3f731e795087c7d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1313 s=129 bp=33 qp=0 pf=0 fnv=5bb20a55c1173bce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1314 s=129 bp=34 qp=0 pf=0 fnv=a316db56073e58a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1315 s=129 bp=35 qp=0 pf=0 fnv=b93f9d1821944ffb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1316 s=129 bp=36 qp=0 pf=0 fnv=8f135d065dab61b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1317 s=129 bp=37 qp=0 pf=0 fnv=b66a58a07ad4118b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1318 s=129 bp=38 qp=0 pf=0 fnv=39d7e0a8977d490b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1319 s=129 bp=39 qp=0 pf=0 fnv=c7cf60b9c0deb4aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1320 s=129 bp=40 qp=0 pf=0 fnv=6e06d1919cfa6ab5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1321 s=129 bp=41 qp=0 pf=0 fnv=08f7ed6660092ce3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1322 s=129 bp=42 qp=0 pf=0 fnv=fe26daa9b2a7b902 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1323 s=129 bp=43 qp=0 pf=0 fnv=fe5fa34e920cf8f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1324 s=129 bp=44 qp=0 pf=0 fnv=47ac0db6e22d0f0a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1325 s=129 bp=45 qp=0 pf=0 fnv=829d5a5b0fbe81ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1326 s=129 bp=46 qp=0 pf=0 fnv=ff71f813e0da43f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1327 s=129 bp=47 qp=0 pf=0 fnv=0520be5d95dc67d4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1328 s=129 bp=48 qp=0 pf=0 fnv=c170afb2516d08a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1329 s=129 bp=49 qp=0 pf=0 fnv=90cd00c0ed7bdd80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1330 s=129 bp=50 qp=0 pf=0 fnv=7f57dfe50c0efdcc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1331 s=129 bp=51 qp=0 pf=0 fnv=7410e942f9954c12 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1332 s=129 bp=52 qp=0 pf=0 fnv=e830411f93630caa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1333 s=129 bp=53 qp=0 pf=0 fnv=39478a6640ecf746 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1334 s=129 bp=54 qp=0 pf=0 fnv=367b6e4b62f09d79 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1335 s=129 bp=55 qp=0 pf=0 fnv=92a9bb000d501eb1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1336 s=129 bp=56 qp=0 pf=0 fnv=5e6051cf4c23a2b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1337 s=129 bp=57 qp=0 pf=0 fnv=b56c87bf141e3a67 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1338 s=129 bp=58 qp=0 pf=0 fnv=7cdd5381e11b296d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1339 s=129 bp=59 qp=0 pf=0 fnv=a8ef82e06ae785e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1340 s=129 bp=60 qp=0 pf=0 fnv=8f0547a9a6e82d8c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1341 s=129 bp=61 qp=0 pf=0 fnv=08e926801308450f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1342 s=129 bp=62 qp=0 pf=0 fnv=32f933c017dd1136 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1343 s=129 bp=63 qp=0 pf=0 fnv=93ca74820a097042 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1344 s=129 bp=64 qp=0 pf=0 fnv=0fb4ee548f8959d0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1345 s=129 bp=65 qp=0 pf=0 fnv=a7ef35dc6e2042b9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1346 s=129 bp=66 qp=0 pf=0 fnv=33ed6cd0099e39cd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1347 s=129 bp=67 qp=0 pf=0 fnv=1a5a4ac18df6644a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1348 s=129 bp=68 qp=0 pf=0 fnv=704a8d7b52936dea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1349 s=129 bp=69 qp=0 pf=0 fnv=e3ee41154dba07d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1350 s=129 bp=70 qp=0 pf=0 fnv=e41f682d572afd80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1351 s=129 bp=71 qp=0 pf=0 fnv=b1af79a895a50910 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1352 s=129 bp=72 qp=0 pf=0 fnv=c49f32ee366640a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1353 s=129 bp=73 qp=0 pf=0 fnv=239e15f3f03ac0c2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1354 s=129 bp=74 qp=0 pf=0 fnv=92c12ed69fe5d7c2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1355 s=129 bp=75 qp=0 pf=0 fnv=d6835e6e269dac12 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1356 s=129 bp=76 qp=0 pf=0 fnv=b1b4a9ef24e75aeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1357 s=129 bp=77 qp=0 pf=0 fnv=53030741e714b9d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1358 s=129 bp=78 qp=0 pf=0 fnv=d5837cbf61d2976c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1359 s=129 bp=79 qp=0 pf=0 fnv=1ddced7f4a8b2dd9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1360 s=256 bp=0 qp=0 pf=0 fnv=61ba48c8ab20cc5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1361 s=256 bp=1 qp=0 pf=0 fnv=ec961d2e441d0b40 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1362 s=256 bp=2 qp=0 pf=0 fnv=191009bd73dc5fbc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1363 s=256 bp=3 qp=0 pf=0 fnv=f0d645b8ea2bef3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1364 s=256 bp=4 qp=0 pf=0 fnv=d24e87dac959d152 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1365 s=256 bp=5 qp=0 pf=0 fnv=33e321ad495af2e1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1366 s=256 bp=6 qp=0 pf=0 fnv=70ae9ae9a65d0f4b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1367 s=256 bp=7 qp=0 pf=0 fnv=19d6c19e87487b86 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1368 s=256 bp=8 qp=0 pf=0 fnv=4bc5fe1f3305f5a6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1369 s=256 bp=9 qp=0 pf=0 fnv=d31e06fb52955cab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1370 s=256 bp=10 qp=0 pf=0 fnv=a412e86f7ee9e998 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1371 s=256 bp=11 qp=0 pf=0 fnv=81251aa254d2cb9c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1372 s=256 bp=12 qp=0 pf=0 fnv=929be02211116869 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1373 s=256 bp=13 qp=0 pf=0 fnv=fa9231d9cf37c9ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1374 s=256 bp=14 qp=0 pf=0 fnv=d80a66f1602e1202 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1375 s=256 bp=15 qp=0 pf=0 fnv=a70db1ebe5049826 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1376 s=256 bp=16 qp=0 pf=0 fnv=a53713afaa57d723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1377 s=256 bp=17 qp=0 pf=0 fnv=8500774b5d6267e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1378 s=256 bp=18 qp=0 pf=0 fnv=cd008cd43d01c808 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1379 s=256 bp=19 qp=0 pf=0 fnv=8472a220cfffc5cc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1380 s=256 bp=20 qp=0 pf=0 fnv=0f93c1d4b2f6bb8a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1381 s=256 bp=21 qp=0 pf=0 fnv=f973b7fb3b2d8f64 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1382 s=256 bp=22 qp=0 pf=0 fnv=5bfe98df07ce7df5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1383 s=256 bp=23 qp=0 pf=0 fnv=bb1992b4f60d266e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1384 s=256 bp=24 qp=0 pf=0 fnv=0e4bf4cb145bc335 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1385 s=256 bp=25 qp=0 pf=0 fnv=4b266c958a5ac837 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1386 s=256 bp=26 qp=0 pf=0 fnv=737cee8638b47d53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1387 s=256 bp=27 qp=0 pf=0 fnv=b82d8bc7bf7a460e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1388 s=256 bp=28 qp=0 pf=0 fnv=e0cfdaf4d74d0c0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1389 s=256 bp=29 qp=0 pf=0 fnv=e41440c7aa51465d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1390 s=256 bp=30 qp=0 pf=0 fnv=3adb8978fc2571ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1391 s=256 bp=31 qp=0 pf=0 fnv=8ecb9ca5571e300a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1392 s=256 bp=32 qp=0 pf=0 fnv=cb91fa25d56df199 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1393 s=256 bp=33 qp=0 pf=0 fnv=368015a034f929dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1394 s=256 bp=34 qp=0 pf=0 fnv=9a8bfa0168fe9510 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1395 s=256 bp=35 qp=0 pf=0 fnv=4897672ae989bb03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1396 s=256 bp=36 qp=0 pf=0 fnv=45dee15cfa39e148 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1397 s=256 bp=37 qp=0 pf=0 fnv=11b12f46e98aed9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1398 s=256 bp=38 qp=0 pf=0 fnv=3c1f8a8f0559a764 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1399 s=256 bp=39 qp=0 pf=0 fnv=050a5f3ea16dbc02 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1400 s=256 bp=40 qp=0 pf=0 fnv=cf7d8f5f6e2a8ea4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1401 s=256 bp=41 qp=0 pf=0 fnv=b94c3706e13ed4e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1402 s=256 bp=42 qp=0 pf=0 fnv=0d7952f8f567784f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1403 s=256 bp=43 qp=0 pf=0 fnv=148db4200e75c743 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1404 s=256 bp=44 qp=0 pf=0 fnv=68919cd918ca57e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1405 s=256 bp=45 qp=0 pf=0 fnv=5228e968d9b64090 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1406 s=256 bp=46 qp=0 pf=0 fnv=d81e7fe69ffd88f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1407 s=256 bp=47 qp=0 pf=0 fnv=c59a8b2d4942b83f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1408 s=256 bp=48 qp=0 pf=0 fnv=32381162b54ce597 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1409 s=256 bp=49 qp=0 pf=0 fnv=772dfa078f44c278 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1410 s=256 bp=50 qp=0 pf=0 fnv=b9b6c6465c5a9a44 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1411 s=256 bp=51 qp=0 pf=0 fnv=212b99c6a204fef9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1412 s=256 bp=52 qp=0 pf=0 fnv=dc1a48829235dadc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1413 s=256 bp=53 qp=0 pf=0 fnv=e086d81f51a04d74 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1414 s=256 bp=54 qp=0 pf=0 fnv=d6af4a535ef123d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1415 s=256 bp=55 qp=0 pf=0 fnv=922078c2061df52e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1416 s=256 bp=56 qp=0 pf=0 fnv=a574e3f9e6ee72ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1417 s=256 bp=57 qp=0 pf=0 fnv=c6e414892226ea7a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1418 s=256 bp=58 qp=0 pf=0 fnv=aa33cfec34a4b2b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1419 s=256 bp=59 qp=0 pf=0 fnv=f221d4585c2775c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1420 s=256 bp=60 qp=0 pf=0 fnv=7b0a5795e56fb1b0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1421 s=256 bp=61 qp=0 pf=0 fnv=d686c2afdb8dca7e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1422 s=256 bp=62 qp=0 pf=0 fnv=d2f9b972663b0aa5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1423 s=256 bp=63 qp=0 pf=0 fnv=ce634d977f36ccd0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1424 s=256 bp=64 qp=0 pf=0 fnv=ef31975835bd2d92 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1425 s=256 bp=65 qp=0 pf=0 fnv=3094a2a434cea4b5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1426 s=256 bp=66 qp=0 pf=0 fnv=3dababb98878c30c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1427 s=256 bp=67 qp=0 pf=0 fnv=d91c7efcc9fa9316 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1428 s=256 bp=68 qp=0 pf=0 fnv=3d478afbc75d6201 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1429 s=256 bp=69 qp=0 pf=0 fnv=4883970a7ad7d841 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1430 s=256 bp=70 qp=0 pf=0 fnv=23ffab1e8ce7945b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1431 s=256 bp=71 qp=0 pf=0 fnv=8b52fda03794ddbb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1432 s=256 bp=72 qp=0 pf=0 fnv=e876123560ca2df6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1433 s=256 bp=73 qp=0 pf=0 fnv=43259d6c61aa293a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1434 s=256 bp=74 qp=0 pf=0 fnv=8160466052f5d3b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1435 s=256 bp=75 qp=0 pf=0 fnv=d82227ade26e1121 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1436 s=256 bp=76 qp=0 pf=0 fnv=1db8b32a2aef4b50 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1437 s=256 bp=77 qp=0 pf=0 fnv=392884f13e79f7f8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1438 s=256 bp=78 qp=0 pf=0 fnv=0b66a2ff640e5a76 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1439 s=256 bp=79 qp=0 pf=0 fnv=a844d40425836507 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1440 s=0 bp=69 qp=0 pf=0 fnv=e28903f5286a227a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1441 s=0 bp=69 qp=1 pf=0 fnv=f959ab2183b4d06d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1442 s=0 bp=69 qp=2 pf=0 fnv=dcc742ea76bd11e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1443 s=0 bp=69 qp=3 pf=0 fnv=c1a5f22155cc2aee b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1444 s=0 bp=69 qp=4 pf=0 fnv=8032bf61fc296c54 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1445 s=0 bp=69 qp=5 pf=0 fnv=9161b2ede6bb4ffa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1446 s=0 bp=69 qp=6 pf=0 fnv=ca230fb328602148 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1447 s=0 bp=69 qp=7 pf=0 fnv=2f748cecbdd6a2cf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1448 s=0 bp=69 qp=8 pf=0 fnv=202f14431410ea6f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1449 s=0 bp=69 qp=9 pf=0 fnv=e5f9c46c49e8400f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1450 s=1 bp=69 qp=0 pf=0 fnv=16792b8a97439edf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1451 s=1 bp=69 qp=1 pf=0 fnv=383f8b910fd350c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1452 s=1 bp=69 qp=2 pf=0 fnv=dcc742ea76bd11e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1453 s=1 bp=69 qp=3 pf=0 fnv=2c4a681967d92aeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1454 s=1 bp=69 qp=4 pf=0 fnv=1c740e707a4accc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1455 s=1 bp=69 qp=5 pf=0 fnv=985aea5d18e99bf6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1456 s=1 bp=69 qp=6 pf=0 fnv=a6d0089dd62081cd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1457 s=1 bp=69 qp=7 pf=0 fnv=ed949bdf945dd278 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1458 s=1 bp=69 qp=8 pf=0 fnv=01d028fce0299c46 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1459 s=1 bp=69 qp=9 pf=0 fnv=8aecbfbf1635754f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1460 s=2 bp=69 qp=0 pf=0 fnv=31e7836f9a622c1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1461 s=2 bp=69 qp=1 pf=0 fnv=231715a9392174fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1462 s=2 bp=69 qp=2 pf=0 fnv=9a1d44a12e31abf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1463 s=2 bp=69 qp=3 pf=0 fnv=dfffe39bf90c7e0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1464 s=2 bp=69 qp=4 pf=0 fnv=2990c2e96c3aa45d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1465 s=2 bp=69 qp=5 pf=0 fnv=51c5cdca9fcd2d81 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1466 s=2 bp=69 qp=6 pf=0 fnv=ac14b72a73455b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1467 s=2 bp=69 qp=7 pf=0 fnv=95447cd41610beba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1468 s=2 bp=69 qp=8 pf=0 fnv=f32b817ed1924e29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1469 s=2 bp=69 qp=9 pf=0 fnv=be9e1dab8da32a77 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1470 s=3 bp=69 qp=0 pf=0 fnv=39a780eb50920f44 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1471 s=3 bp=69 qp=1 pf=0 fnv=888ff40251bc5398 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1472 s=3 bp=69 qp=2 pf=0 fnv=9a1d44a12e31abf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1473 s=3 bp=69 qp=3 pf=0 fnv=71d98d2fb791511f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1474 s=3 bp=69 qp=4 pf=0 fnv=d273cc22d5c2410e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1475 s=3 bp=69 qp=5 pf=0 fnv=1e37656a42363d29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1476 s=3 bp=69 qp=6 pf=0 fnv=a795b308be5b900c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1477 s=3 bp=69 qp=7 pf=0 fnv=4f9e221770e64387 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1478 s=3 bp=69 qp=8 pf=0 fnv=3d4a5bad5403f20e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1479 s=3 bp=69 qp=9 pf=0 fnv=581b709219ed1d05 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1480 s=4 bp=69 qp=0 pf=0 fnv=3b2d49ac2cb0625b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1481 s=4 bp=69 qp=1 pf=0 fnv=d37b87f70624f03a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1482 s=4 bp=69 qp=2 pf=0 fnv=90385f614d221643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1483 s=4 bp=69 qp=3 pf=0 fnv=4acce495f20311db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1484 s=4 bp=69 qp=4 pf=0 fnv=786255a7065c05fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1485 s=4 bp=69 qp=5 pf=0 fnv=5f93e2ff9c86ace6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1486 s=4 bp=69 qp=6 pf=0 fnv=bb33ee8a51904a10 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1487 s=4 bp=69 qp=7 pf=0 fnv=f55d4aca362c1e50 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1488 s=4 bp=69 qp=8 pf=0 fnv=540b3e7b267592d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1489 s=4 bp=69 qp=9 pf=0 fnv=b4154f1ff2197c54 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1490 s=7 bp=69 qp=0 pf=0 fnv=2cea0d1a19307b5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1491 s=7 bp=69 qp=1 pf=0 fnv=75bbad5177896be9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1492 s=7 bp=69 qp=2 pf=0 fnv=bfa215040cd78553 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1493 s=7 bp=69 qp=3 pf=0 fnv=423ec182c59c9b22 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1494 s=7 bp=69 qp=4 pf=0 fnv=d2a72e1cf9a77f17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1495 s=7 bp=69 qp=5 pf=0 fnv=ad4f718cb54b1961 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1496 s=7 bp=69 qp=6 pf=0 fnv=81ed49ec3aad0ae8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1497 s=7 bp=69 qp=7 pf=0 fnv=607726f8ce136170 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1498 s=7 bp=69 qp=8 pf=0 fnv=e114b0168cdf7e2d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1499 s=7 bp=69 qp=9 pf=0 fnv=08f1f42ce7e42069 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1500 s=8 bp=69 qp=0 pf=0 fnv=d867a0ca2295a251 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1501 s=8 bp=69 qp=1 pf=0 fnv=9d48445dd1c93e5c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1502 s=8 bp=69 qp=2 pf=0 fnv=c2318a67e7993823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1503 s=8 bp=69 qp=3 pf=0 fnv=5f859b49cb3cb40a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1504 s=8 bp=69 qp=4 pf=0 fnv=1e09629f5da62353 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1505 s=8 bp=69 qp=5 pf=0 fnv=3f513000b7e77d7c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1506 s=8 bp=69 qp=6 pf=0 fnv=c9f6ed7c0b7bd59a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1507 s=8 bp=69 qp=7 pf=0 fnv=cc6ca806e65489a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1508 s=8 bp=69 qp=8 pf=0 fnv=3984ee5965fd06c8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1509 s=8 bp=69 qp=9 pf=0 fnv=803f8b4babe8a08a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1510 s=15 bp=69 qp=0 pf=0 fnv=9d26e88a4b21c951 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1511 s=15 bp=69 qp=1 pf=0 fnv=fcd9ef778a8a38ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1512 s=15 bp=69 qp=2 pf=0 fnv=980ee0f285ebab93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1513 s=15 bp=69 qp=3 pf=0 fnv=c7ffc1ee1535f7df b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1514 s=15 bp=69 qp=4 pf=0 fnv=604a722911805b8c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1515 s=15 bp=69 qp=5 pf=0 fnv=9675766a611cb5ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1516 s=15 bp=69 qp=6 pf=0 fnv=23bc1f612f2431c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1517 s=15 bp=69 qp=7 pf=0 fnv=6b43ec5e6ed70f66 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1518 s=15 bp=69 qp=8 pf=0 fnv=d28dbe07233f03a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1519 s=15 bp=69 qp=9 pf=0 fnv=2706478eaed6a5be b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1520 s=16 bp=69 qp=0 pf=0 fnv=7006f91269548064 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1521 s=16 bp=69 qp=1 pf=0 fnv=e37f0c92d94b31ae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1522 s=16 bp=69 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1523 s=16 bp=69 qp=3 pf=0 fnv=537a1fe2bed2ce26 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1524 s=16 bp=69 qp=4 pf=0 fnv=416061b6a261317d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1525 s=16 bp=69 qp=5 pf=0 fnv=22dbdc4a8528169b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1526 s=16 bp=69 qp=6 pf=0 fnv=0d1a25a21ebf5a2e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1527 s=16 bp=69 qp=7 pf=0 fnv=ecf6cd5a70bc2671 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1528 s=16 bp=69 qp=8 pf=0 fnv=f601007d2ef49030 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1529 s=16 bp=69 qp=9 pf=0 fnv=4e4506c0df536811 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1530 s=17 bp=69 qp=0 pf=0 fnv=22514cebc2acbf8c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1531 s=17 bp=69 qp=1 pf=0 fnv=f837694c36a32142 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1532 s=17 bp=69 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1533 s=17 bp=69 qp=3 pf=0 fnv=c788e6a01c062421 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1534 s=17 bp=69 qp=4 pf=0 fnv=d2be0aaaccc79507 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1535 s=17 bp=69 qp=5 pf=0 fnv=6e5cde79a3405b06 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1536 s=17 bp=69 qp=6 pf=0 fnv=a383a877cf69c1c2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1537 s=17 bp=69 qp=7 pf=0 fnv=ae3308bf3f1e6c62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1538 s=17 bp=69 qp=8 pf=0 fnv=dfaa674881ea3c14 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1539 s=17 bp=69 qp=9 pf=0 fnv=196ec3343c62c787 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1540 s=31 bp=69 qp=0 pf=0 fnv=c420ccb3f03485c0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1541 s=31 bp=69 qp=1 pf=0 fnv=5c24594c3dd64c87 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1542 s=31 bp=69 qp=2 pf=0 fnv=42de96f67300feb4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1543 s=31 bp=69 qp=3 pf=0 fnv=390bbc2f8a338487 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1544 s=31 bp=69 qp=4 pf=0 fnv=b7ec832fc2a0c042 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1545 s=31 bp=69 qp=5 pf=0 fnv=09d268431d9e60a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1546 s=31 bp=69 qp=6 pf=0 fnv=c586d8099a35b86f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1547 s=31 bp=69 qp=7 pf=0 fnv=6b3592916c94262a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1548 s=31 bp=69 qp=8 pf=0 fnv=9cb8e499a48af28c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1549 s=31 bp=69 qp=9 pf=0 fnv=887739b518bfee30 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1550 s=32 bp=69 qp=0 pf=0 fnv=4f98f0b197550ec6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1551 s=32 bp=69 qp=1 pf=0 fnv=5196f2cbcbe6fab8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1552 s=32 bp=69 qp=2 pf=0 fnv=899dc1d18b75c6a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1553 s=32 bp=69 qp=3 pf=0 fnv=a01fa6b5ade7a2b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1554 s=32 bp=69 qp=4 pf=0 fnv=485c8945c3819bcf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1555 s=32 bp=69 qp=5 pf=0 fnv=b3bab748ff413ad1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1556 s=32 bp=69 qp=6 pf=0 fnv=381083f679003e1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1557 s=32 bp=69 qp=7 pf=0 fnv=ea487990182f68fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1558 s=32 bp=69 qp=8 pf=0 fnv=7d4c727c9ecf19d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1559 s=32 bp=69 qp=9 pf=0 fnv=ac1ab080b4d45630 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1560 s=33 bp=69 qp=0 pf=0 fnv=297dec892114cf59 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1561 s=33 bp=69 qp=1 pf=0 fnv=cdda47b8f9f3997d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1562 s=33 bp=69 qp=2 pf=0 fnv=574bcfc4796cf90c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1563 s=33 bp=69 qp=3 pf=0 fnv=903808ae3e391e91 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1564 s=33 bp=69 qp=4 pf=0 fnv=ac2351e7012491dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1565 s=33 bp=69 qp=5 pf=0 fnv=f42a67b88eef0803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1566 s=33 bp=69 qp=6 pf=0 fnv=fc4a454e49daa35e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1567 s=33 bp=69 qp=7 pf=0 fnv=0149d9a05c8a5fe7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1568 s=33 bp=69 qp=8 pf=0 fnv=036d3a12344d8b2e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1569 s=33 bp=69 qp=9 pf=0 fnv=ceb930d645bda048 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1570 s=64 bp=69 qp=0 pf=0 fnv=bd0b13fbdacc8289 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1571 s=64 bp=69 qp=1 pf=0 fnv=dbd742fbba59947c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1572 s=64 bp=69 qp=2 pf=0 fnv=1b0ba9a9440d5654 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1573 s=64 bp=69 qp=3 pf=0 fnv=f4edc01847e99204 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1574 s=64 bp=69 qp=4 pf=0 fnv=9dde3f1e860c5e4e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1575 s=64 bp=69 qp=5 pf=0 fnv=344aa0b55aa93f8e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1576 s=64 bp=69 qp=6 pf=0 fnv=02ea0e754297182d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1577 s=64 bp=69 qp=7 pf=0 fnv=4f880c8cabd34e06 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1578 s=64 bp=69 qp=8 pf=0 fnv=bd36188e79625395 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1579 s=64 bp=69 qp=9 pf=0 fnv=0f4c31d5642d7e89 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1580 s=127 bp=69 qp=0 pf=0 fnv=669332b73ebfa225 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1581 s=127 bp=69 qp=1 pf=0 fnv=c4ac993febcd3dbf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1582 s=127 bp=69 qp=2 pf=0 fnv=bfd753d5f9080bfd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1583 s=127 bp=69 qp=3 pf=0 fnv=9d4730585d14fbf6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1584 s=127 bp=69 qp=4 pf=0 fnv=1cba9714ac36c85e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1585 s=127 bp=69 qp=5 pf=0 fnv=56063e8582ae8329 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1586 s=127 bp=69 qp=6 pf=0 fnv=a2e6d20f56f1da8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1587 s=127 bp=69 qp=7 pf=0 fnv=7b0f748b3a9901f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1588 s=127 bp=69 qp=8 pf=0 fnv=cac1ff2917fdf728 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1589 s=127 bp=69 qp=9 pf=0 fnv=8f2e8023478d5430 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1590 s=128 bp=69 qp=0 pf=0 fnv=79bee2f3c919ebd7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1591 s=128 bp=69 qp=1 pf=0 fnv=93427c993d0d500b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1592 s=128 bp=69 qp=2 pf=0 fnv=dad14bfffc4c9eba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1593 s=128 bp=69 qp=3 pf=0 fnv=be0b0336916a03aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1594 s=128 bp=69 qp=4 pf=0 fnv=d463d8efae2d3cab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1595 s=128 bp=69 qp=5 pf=0 fnv=c34ef04e16fa1f3d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1596 s=128 bp=69 qp=6 pf=0 fnv=9d0f1848ffeddc27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1597 s=128 bp=69 qp=7 pf=0 fnv=6cfc611d2dfff8b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1598 s=128 bp=69 qp=8 pf=0 fnv=7279aa308757de78 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1599 s=128 bp=69 qp=9 pf=0 fnv=3211b9dc97026e69 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1600 s=129 bp=69 qp=0 pf=0 fnv=2ad08f4b935f548e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1601 s=129 bp=69 qp=1 pf=0 fnv=83a5d45018258b56 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1602 s=129 bp=69 qp=2 pf=0 fnv=7353571b4aa1c5f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1603 s=129 bp=69 qp=3 pf=0 fnv=48a55d108e3dfcc4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1604 s=129 bp=69 qp=4 pf=0 fnv=007dee9640a0ca68 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1605 s=129 bp=69 qp=5 pf=0 fnv=6d9e9b9b0bc1b968 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1606 s=129 bp=69 qp=6 pf=0 fnv=0575651388993c81 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1607 s=129 bp=69 qp=7 pf=0 fnv=45ab8c0187c7ec19 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1608 s=129 bp=69 qp=8 pf=0 fnv=694e052c27572316 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1609 s=129 bp=69 qp=9 pf=0 fnv=19629fa85a1e6daf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1610 s=256 bp=69 qp=0 pf=0 fnv=b10e143e76d05be4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1611 s=256 bp=69 qp=1 pf=0 fnv=f0b733cee279bf6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1612 s=256 bp=69 qp=2 pf=0 fnv=d749296972302dd5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1613 s=256 bp=69 qp=3 pf=0 fnv=6fd4fe68077cb0d4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1614 s=256 bp=69 qp=4 pf=0 fnv=ee2b1a3aa18f8f08 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1615 s=256 bp=69 qp=5 pf=0 fnv=992c3326a380e713 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1616 s=256 bp=69 qp=6 pf=0 fnv=a4f412d8d3f165bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1617 s=256 bp=69 qp=7 pf=0 fnv=3f608e72fd0ca9fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1618 s=256 bp=69 qp=8 pf=0 fnv=01e7c580c715160d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1619 s=256 bp=69 qp=9 pf=0 fnv=03a3d8ebb9616495 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1620 s=0 bp=69 qp=0 pf=0 fnv=9b279260b7868447 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1621 s=0 bp=69 qp=0 pf=1 fnv=16d7b10a3b5c3ccd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1622 s=0 bp=69 qp=0 pf=2 fnv=ca4a74410b4021d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1623 s=0 bp=69 qp=0 pf=3 fnv=19865840e0516ecf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1624 s=0 bp=69 qp=0 pf=4 fnv=1589cae66f8de282 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1625 s=1 bp=69 qp=0 pf=0 fnv=81a06d337980ac14 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1626 s=1 bp=69 qp=0 pf=1 fnv=abd7a388260b0ed5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1627 s=1 bp=69 qp=0 pf=2 fnv=bace5f81b1f36707 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1628 s=1 bp=69 qp=0 pf=3 fnv=129cd553f2e607ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1629 s=1 bp=69 qp=0 pf=4 fnv=102a7a6f1e6d71dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1630 s=2 bp=69 qp=0 pf=0 fnv=4842a071a07a8a73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1631 s=2 bp=69 qp=0 pf=1 fnv=cb8f542178110dfb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1632 s=2 bp=69 qp=0 pf=2 fnv=4ab0947f7386d21f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1633 s=2 bp=69 qp=0 pf=3 fnv=1c5e47381722b7f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1634 s=2 bp=69 qp=0 pf=4 fnv=6e430177e37f450a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1635 s=3 bp=69 qp=0 pf=0 fnv=c91442a5a60a125d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1636 s=3 bp=69 qp=0 pf=1 fnv=61cbd61cc562da41 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1637 s=3 bp=69 qp=0 pf=2 fnv=ed5896e85aa3ddd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1638 s=3 bp=69 qp=0 pf=3 fnv=8c879035f15579c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1639 s=3 bp=69 qp=0 pf=4 fnv=4769c83e74e4967f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1640 s=4 bp=69 qp=0 pf=0 fnv=fe99782ce61160a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1641 s=4 bp=69 qp=0 pf=1 fnv=69db31b35dd97a06 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1642 s=4 bp=69 qp=0 pf=2 fnv=a88cfb31f3ff83e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1643 s=4 bp=69 qp=0 pf=3 fnv=6666c1c51fcebe53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1644 s=4 bp=69 qp=0 pf=4 fnv=0f4831c1ed1c2c0d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1645 s=7 bp=69 qp=0 pf=0 fnv=764f0b8f93bc25eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1646 s=7 bp=69 qp=0 pf=1 fnv=19f66cb9e95b2bef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1647 s=7 bp=69 qp=0 pf=2 fnv=d5b7c69d8203c5a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1648 s=7 bp=69 qp=0 pf=3 fnv=865c6f31d1cd76bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1649 s=7 bp=69 qp=0 pf=4 fnv=7b16aa7fab39f70b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1650 s=8 bp=69 qp=0 pf=0 fnv=87a36933be7f9f5d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1651 s=8 bp=69 qp=0 pf=1 fnv=cdb43338a9b7a6b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1652 s=8 bp=69 qp=0 pf=2 fnv=60b74b63def48bd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1653 s=8 bp=69 qp=0 pf=3 fnv=a113899d80575026 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1654 s=8 bp=69 qp=0 pf=4 fnv=8ae110a12e08d79a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1655 s=15 bp=69 qp=0 pf=0 fnv=ffa20e65e39c28d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1656 s=15 bp=69 qp=0 pf=1 fnv=e4e05320e0af5765 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1657 s=15 bp=69 qp=0 pf=2 fnv=47e3c4840b4fed88 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1658 s=15 bp=69 qp=0 pf=3 fnv=0ab885d345368a1a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1659 s=15 bp=69 qp=0 pf=4 fnv=76606030132ce632 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1660 s=16 bp=69 qp=0 pf=0 fnv=5358ad0e253254dc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1661 s=16 bp=69 qp=0 pf=1 fnv=bf31b89dd60d66f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1662 s=16 bp=69 qp=0 pf=2 fnv=19588693a76ab45a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1663 s=16 bp=69 qp=0 pf=3 fnv=cdcc2ae9980dd656 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1664 s=16 bp=69 qp=0 pf=4 fnv=8129c17c4937517e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1665 s=17 bp=69 qp=0 pf=0 fnv=4ca54e737aef41dd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1666 s=17 bp=69 qp=0 pf=1 fnv=9c6303a55bf8441f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1667 s=17 bp=69 qp=0 pf=2 fnv=f71332a7c598fc92 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1668 s=17 bp=69 qp=0 pf=3 fnv=28f28025ff1705ee b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1669 s=17 bp=69 qp=0 pf=4 fnv=6ada349ea4b8913b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1670 s=31 bp=69 qp=0 pf=0 fnv=f28ae5783ff3d463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1671 s=31 bp=69 qp=0 pf=1 fnv=65bad6696baac790 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1672 s=31 bp=69 qp=0 pf=2 fnv=8170aa77456fcde8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1673 s=31 bp=69 qp=0 pf=3 fnv=01dcf78219c15592 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1674 s=31 bp=69 qp=0 pf=4 fnv=922eaacf709df897 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1675 s=32 bp=69 qp=0 pf=0 fnv=a87a5125322ab10d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1676 s=32 bp=69 qp=0 pf=1 fnv=13d59c06649587e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1677 s=32 bp=69 qp=0 pf=2 fnv=cc411776966b3714 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1678 s=32 bp=69 qp=0 pf=3 fnv=b07b8074f89f1e85 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1679 s=32 bp=69 qp=0 pf=4 fnv=6dabe9e90257a2ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1680 s=33 bp=69 qp=0 pf=0 fnv=17d29387ac49689b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1681 s=33 bp=69 qp=0 pf=1 fnv=3137d7afd9133991 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1682 s=33 bp=69 qp=0 pf=2 fnv=67f7321b421750e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1683 s=33 bp=69 qp=0 pf=3 fnv=92fc773711a531c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1684 s=33 bp=69 qp=0 pf=4 fnv=abccb6edfc8a46a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1685 s=64 bp=69 qp=0 pf=0 fnv=0c96f524f4b8b480 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1686 s=64 bp=69 qp=0 pf=1 fnv=1ddb9165199cd6ec b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1687 s=64 bp=69 qp=0 pf=2 fnv=619ce84e7f5b9ccd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1688 s=64 bp=69 qp=0 pf=3 fnv=e71bb8335d7165a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1689 s=64 bp=69 qp=0 pf=4 fnv=376a3dd789cecf09 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1690 s=127 bp=69 qp=0 pf=0 fnv=1d9c221450f16ee1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1691 s=127 bp=69 qp=0 pf=1 fnv=63a9535203def2e4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1692 s=127 bp=69 qp=0 pf=2 fnv=b81e416bb0038a64 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1693 s=127 bp=69 qp=0 pf=3 fnv=5cbae9cd17c740ac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1694 s=127 bp=69 qp=0 pf=4 fnv=f3100516b0506132 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1695 s=128 bp=69 qp=0 pf=0 fnv=37f943e047c88227 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1696 s=128 bp=69 qp=0 pf=1 fnv=9f553f71debd5c2a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1697 s=128 bp=69 qp=0 pf=2 fnv=b8c54099e948f343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1698 s=128 bp=69 qp=0 pf=3 fnv=53ee5a71f78bb361 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1699 s=128 bp=69 qp=0 pf=4 fnv=5d34cd089101674a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1700 s=129 bp=69 qp=0 pf=0 fnv=63f876f6bebce3e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1701 s=129 bp=69 qp=0 pf=1 fnv=891de9a62651fe80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1702 s=129 bp=69 qp=0 pf=2 fnv=a1071b4af542c9bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1703 s=129 bp=69 qp=0 pf=3 fnv=378525a26ae819fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1704 s=129 bp=69 qp=0 pf=4 fnv=de0151b644dec6c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1705 s=256 bp=69 qp=0 pf=0 fnv=871bf154d18bd189 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1706 s=256 bp=69 qp=0 pf=1 fnv=7ae0f0f972564d91 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1707 s=256 bp=69 qp=0 pf=2 fnv=1df06388164d9647 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1708 s=256 bp=69 qp=0 pf=3 fnv=f4c932c6ae8d1fa5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1709 s=256 bp=69 qp=0 pf=4 fnv=946ffff7dc7fe4b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1710 s=16 bp=0 qp=0 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1711 s=16 bp=0 qp=1 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1712 s=16 bp=0 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1713 s=16 bp=0 qp=3 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1714 s=16 bp=0 qp=4 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1715 s=16 bp=0 qp=5 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1716 s=16 bp=0 qp=6 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1717 s=16 bp=0 qp=7 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1718 s=16 bp=0 qp=8 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1719 s=16 bp=0 qp=9 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1720 s=16 bp=1 qp=0 pf=0 fnv=d377e4b33fcbd9c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1721 s=16 bp=1 qp=1 pf=0 fnv=d956eb9645bdb64f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1722 s=16 bp=1 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1723 s=16 bp=1 qp=3 pf=0 fnv=233ac5e180dde48e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1724 s=16 bp=1 qp=4 pf=0 fnv=1ce839d9014614e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1725 s=16 bp=1 qp=5 pf=0 fnv=67f6e2ef0350159c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1726 s=16 bp=1 qp=6 pf=0 fnv=5f7d966939b4a026 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1727 s=16 bp=1 qp=7 pf=0 fnv=c1f996ec643c9a44 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1728 s=16 bp=1 qp=8 pf=0 fnv=044d84a86bf2bb18 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1729 s=16 bp=1 qp=9 pf=0 fnv=539efb0e9df526fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1730 s=16 bp=2 qp=0 pf=0 fnv=1c876262d141135c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1731 s=16 bp=2 qp=1 pf=0 fnv=44aa66aaecf1ad34 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1732 s=16 bp=2 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1733 s=16 bp=2 qp=3 pf=0 fnv=af0175547c8821e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1734 s=16 bp=2 qp=4 pf=0 fnv=dd1438134e64b068 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1735 s=16 bp=2 qp=5 pf=0 fnv=49e0c9f29e395f81 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1736 s=16 bp=2 qp=6 pf=0 fnv=54a84a5425a8445d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1737 s=16 bp=2 qp=7 pf=0 fnv=ebab527be305b6ea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1738 s=16 bp=2 qp=8 pf=0 fnv=ac91123757c1bf2f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1739 s=16 bp=2 qp=9 pf=0 fnv=a0181e296390da98 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1740 s=16 bp=3 qp=0 pf=0 fnv=7e7e8dfafab932b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1741 s=16 bp=3 qp=1 pf=0 fnv=2b3b4bfca54a270e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1742 s=16 bp=3 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1743 s=16 bp=3 qp=3 pf=0 fnv=9d0bad02edb63213 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1744 s=16 bp=3 qp=4 pf=0 fnv=fb30cd5ccf23b357 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1745 s=16 bp=3 qp=5 pf=0 fnv=2468d5a7816e2121 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1746 s=16 bp=3 qp=6 pf=0 fnv=4a40b464ca0f351c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1747 s=16 bp=3 qp=7 pf=0 fnv=d2a21b57aabd1e1a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1748 s=16 bp=3 qp=8 pf=0 fnv=0727d1e9b6d292f5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1749 s=16 bp=3 qp=9 pf=0 fnv=999029787e19f850 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1750 s=16 bp=4 qp=0 pf=0 fnv=b0327d47a23ff025 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1751 s=16 bp=4 qp=1 pf=0 fnv=67ab2fa72e5f560a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1752 s=16 bp=4 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1753 s=16 bp=4 qp=3 pf=0 fnv=87e2e805eebd91e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1754 s=16 bp=4 qp=4 pf=0 fnv=366c7dfbe0255365 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1755 s=16 bp=4 qp=5 pf=0 fnv=40f4cfc1ee0698c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1756 s=16 bp=4 qp=6 pf=0 fnv=ac0f5d020e014e7d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1757 s=16 bp=4 qp=7 pf=0 fnv=7dc1eaccd503dbc5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1758 s=16 bp=4 qp=8 pf=0 fnv=8c8577fa8d06c4a0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1759 s=16 bp=4 qp=9 pf=0 fnv=fcf278f94b2a7eae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1760 s=16 bp=5 qp=0 pf=0 fnv=34f747f949553f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1761 s=16 bp=5 qp=1 pf=0 fnv=34f747f949553f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1762 s=16 bp=5 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1763 s=16 bp=5 qp=3 pf=0 fnv=9684dafd181ca0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1764 s=16 bp=5 qp=4 pf=0 fnv=c167172dc58c7d63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1765 s=16 bp=5 qp=5 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1766 s=16 bp=5 qp=6 pf=0 fnv=34f747f949553f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1767 s=16 bp=5 qp=7 pf=0 fnv=34f747f949553f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1768 s=16 bp=5 qp=8 pf=0 fnv=61afadf5b94ed563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1769 s=16 bp=5 qp=9 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1770 s=16 bp=6 qp=0 pf=0 fnv=3a90780c52fde963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1771 s=16 bp=6 qp=1 pf=0 fnv=3a90780c52fde963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1772 s=16 bp=6 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1773 s=16 bp=6 qp=3 pf=0 fnv=fbfde08270658963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1774 s=16 bp=6 qp=4 pf=0 fnv=cdd90d250b3fd3e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1775 s=16 bp=6 qp=5 pf=0 fnv=cdd90d250b3fd3e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1776 s=16 bp=6 qp=6 pf=0 fnv=626780dc00945c23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1777 s=16 bp=6 qp=7 pf=0 fnv=3a90780c52fde963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1778 s=16 bp=6 qp=8 pf=0 fnv=efa7e929c4ccfde3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1779 s=16 bp=6 qp=9 pf=0 fnv=a6e238b0ec7a8743 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1780 s=16 bp=7 qp=0 pf=0 fnv=98b66d4c0efcb423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1781 s=16 bp=7 qp=1 pf=0 fnv=2f11c1f411fa3343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1782 s=16 bp=7 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1783 s=16 bp=7 qp=3 pf=0 fnv=3a6cc1596eef8ac3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1784 s=16 bp=7 qp=4 pf=0 fnv=b408181257fa2763 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1785 s=16 bp=7 qp=5 pf=0 fnv=1d8b1e4741ed67a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1786 s=16 bp=7 qp=6 pf=0 fnv=7e18885d53cd8163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1787 s=16 bp=7 qp=7 pf=0 fnv=98b66d4c0efcb423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1788 s=16 bp=7 qp=8 pf=0 fnv=94335369104e4ce3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1789 s=16 bp=7 qp=9 pf=0 fnv=912b5ac9b700e443 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1790 s=16 bp=8 qp=0 pf=0 fnv=75000ce23b6456c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1791 s=16 bp=8 qp=1 pf=0 fnv=d916253fb510a163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1792 s=16 bp=8 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1793 s=16 bp=8 qp=3 pf=0 fnv=139c5839c50b7863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1794 s=16 bp=8 qp=4 pf=0 fnv=ddd84b1c31f463c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1795 s=16 bp=8 qp=5 pf=0 fnv=ba7ed0c3c2adca23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1796 s=16 bp=8 qp=6 pf=0 fnv=77ef26028d0b2243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1797 s=16 bp=8 qp=7 pf=0 fnv=40860cc9818871a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1798 s=16 bp=8 qp=8 pf=0 fnv=a1046b578883f963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1799 s=16 bp=8 qp=9 pf=0 fnv=637e3030cc41c9c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1800 s=16 bp=9 qp=0 pf=0 fnv=9d7616238376fb23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1801 s=16 bp=9 qp=1 pf=0 fnv=c5917afdf117cda3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1802 s=16 bp=9 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1803 s=16 bp=9 qp=3 pf=0 fnv=9d7616238376fb23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1804 s=16 bp=9 qp=4 pf=0 fnv=bfb0cc2fd6a19e63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1805 s=16 bp=9 qp=5 pf=0 fnv=db1363754583dfa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1806 s=16 bp=9 qp=6 pf=0 fnv=a75036d64a5fbf23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1807 s=16 bp=9 qp=7 pf=0 fnv=a75036d64a5fbf23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1808 s=16 bp=9 qp=8 pf=0 fnv=ff14d4f9999af9e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1809 s=16 bp=9 qp=9 pf=0 fnv=9d7616238376fb23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1810 s=16 bp=10 qp=0 pf=0 fnv=0f84eb5df2160fc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1811 s=16 bp=10 qp=1 pf=0 fnv=1bb4da1819a5ed63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1812 s=16 bp=10 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1813 s=16 bp=10 qp=3 pf=0 fnv=4c3689e35c1be163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1814 s=16 bp=10 qp=4 pf=0 fnv=960bcbcf47d07d03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1815 s=16 bp=10 qp=5 pf=0 fnv=8cfe462932ee1ac3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1816 s=16 bp=10 qp=6 pf=0 fnv=761ad26211219fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1817 s=16 bp=10 qp=7 pf=0 fnv=da78a89aeac7a923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1818 s=16 bp=10 qp=8 pf=0 fnv=c907bcd6173bf023 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1819 s=16 bp=10 qp=9 pf=0 fnv=f6d28878b3cb2443 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1820 s=16 bp=11 qp=0 pf=0 fnv=f0c74edf48f9cfe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1821 s=16 bp=11 qp=1 pf=0 fnv=f0c74edf48f9cfe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1822 s=16 bp=11 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1823 s=16 bp=11 qp=3 pf=0 fnv=034ee052b2e0e3c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1824 s=16 bp=11 qp=4 pf=0 fnv=e0787940f2b22563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1825 s=16 bp=11 qp=5 pf=0 fnv=4138d13f041e82a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1826 s=16 bp=11 qp=6 pf=0 fnv=987382c8e36bdba3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1827 s=16 bp=11 qp=7 pf=0 fnv=e58b7e61cdd2dfa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1828 s=16 bp=11 qp=8 pf=0 fnv=90891cefaa6849e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1829 s=16 bp=11 qp=9 pf=0 fnv=f0c74edf48f9cfe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1830 s=16 bp=12 qp=0 pf=0 fnv=7cac736eca06a0a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1831 s=16 bp=12 qp=1 pf=0 fnv=7cac736eca06a0a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1832 s=16 bp=12 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1833 s=16 bp=12 qp=3 pf=0 fnv=9d77ea48475530a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1834 s=16 bp=12 qp=4 pf=0 fnv=5241be486bdfc503 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1835 s=16 bp=12 qp=5 pf=0 fnv=98479bf03b3f6063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1836 s=16 bp=12 qp=6 pf=0 fnv=aacf2459062c8c23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1837 s=16 bp=12 qp=7 pf=0 fnv=3d8208571aec5823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1838 s=16 bp=12 qp=8 pf=0 fnv=bec95737da8f8dc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1839 s=16 bp=12 qp=9 pf=0 fnv=75f037466ef95423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1840 s=16 bp=13 qp=0 pf=0 fnv=6433d580449727c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1841 s=16 bp=13 qp=1 pf=0 fnv=6433d580449727c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1842 s=16 bp=13 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1843 s=16 bp=13 qp=3 pf=0 fnv=b55368390c998923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1844 s=16 bp=13 qp=4 pf=0 fnv=422b277bf4347e93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1845 s=16 bp=13 qp=5 pf=0 fnv=9d28dd178802a3e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1846 s=16 bp=13 qp=6 pf=0 fnv=06f6702775d352b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1847 s=16 bp=13 qp=7 pf=0 fnv=6433d580449727c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1848 s=16 bp=13 qp=8 pf=0 fnv=69b09e95b6781493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1849 s=16 bp=13 qp=9 pf=0 fnv=bbb0888663956923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1850 s=16 bp=14 qp=0 pf=0 fnv=38bf1395174341ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1851 s=16 bp=14 qp=1 pf=0 fnv=684aef025cb898bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1852 s=16 bp=14 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1853 s=16 bp=14 qp=3 pf=0 fnv=a31452e48c4986f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1854 s=16 bp=14 qp=4 pf=0 fnv=55016f5f4c471f63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1855 s=16 bp=14 qp=5 pf=0 fnv=f1f23600f93a8def b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1856 s=16 bp=14 qp=6 pf=0 fnv=c76088edd9a026bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1857 s=16 bp=14 qp=7 pf=0 fnv=38bf1395174341ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1858 s=16 bp=14 qp=8 pf=0 fnv=ea54672741686aab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1859 s=16 bp=14 qp=9 pf=0 fnv=5d9200a5b2224d4d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1860 s=16 bp=15 qp=0 pf=0 fnv=579c6fe37e35d463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1861 s=16 bp=15 qp=1 pf=0 fnv=c57829f6feed2b93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1862 s=16 bp=15 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1863 s=16 bp=15 qp=3 pf=0 fnv=5643f790a55eadc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1864 s=16 bp=15 qp=4 pf=0 fnv=fa0903ada703f023 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1865 s=16 bp=15 qp=5 pf=0 fnv=aa68ab11698f5053 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1866 s=16 bp=15 qp=6 pf=0 fnv=ed1f2c4460a3dc63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1867 s=16 bp=15 qp=7 pf=0 fnv=18e8358c50e95f2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1868 s=16 bp=15 qp=8 pf=0 fnv=a95c60e1dd72b5eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1869 s=16 bp=15 qp=9 pf=0 fnv=1063d61cdd00c4fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1870 s=16 bp=16 qp=0 pf=0 fnv=dde9e2ba52b63def b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1871 s=16 bp=16 qp=1 pf=0 fnv=6929be8fa417d673 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1872 s=16 bp=16 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1873 s=16 bp=16 qp=3 pf=0 fnv=1b933417aba88ed3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1874 s=16 bp=16 qp=4 pf=0 fnv=9d8347ce9adef3eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1875 s=16 bp=16 qp=5 pf=0 fnv=a9fd3353ee1ca647 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1876 s=16 bp=16 qp=6 pf=0 fnv=dde9e2ba52b63def b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1877 s=16 bp=16 qp=7 pf=0 fnv=5e9969a7b5e4be83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1878 s=16 bp=16 qp=8 pf=0 fnv=71ddcfc20628a653 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1879 s=16 bp=16 qp=9 pf=0 fnv=01fb279383239103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1880 s=16 bp=17 qp=0 pf=0 fnv=dbe7d255e59b59e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1881 s=16 bp=17 qp=1 pf=0 fnv=9b4a39c867a2a3d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1882 s=16 bp=17 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1883 s=16 bp=17 qp=3 pf=0 fnv=33696d0d3804e123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1884 s=16 bp=17 qp=4 pf=0 fnv=5ad2fa24f7265ca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1885 s=16 bp=17 qp=5 pf=0 fnv=0b93353f38c631f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1886 s=16 bp=17 qp=6 pf=0 fnv=138d636026359f73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1887 s=16 bp=17 qp=7 pf=0 fnv=f80c844e600ca2b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1888 s=16 bp=17 qp=8 pf=0 fnv=6d2b799d018430e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1889 s=16 bp=17 qp=9 pf=0 fnv=ddf7d24a2e6fd043 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1890 s=16 bp=18 qp=0 pf=0 fnv=4b13540e4c90da53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1891 s=16 bp=18 qp=1 pf=0 fnv=4b13540e4c90da53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1892 s=16 bp=18 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1893 s=16 bp=18 qp=3 pf=0 fnv=682142fd5776f0c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1894 s=16 bp=18 qp=4 pf=0 fnv=a85dee6573c3163b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1895 s=16 bp=18 qp=5 pf=0 fnv=23635366e4529b7f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1896 s=16 bp=18 qp=6 pf=0 fnv=952c6c6066e9d32b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1897 s=16 bp=18 qp=7 pf=0 fnv=1de1332407c79a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1898 s=16 bp=18 qp=8 pf=0 fnv=034a88a697344833 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1899 s=16 bp=18 qp=9 pf=0 fnv=0dfe1483038fd25f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1900 s=16 bp=19 qp=0 pf=0 fnv=fd2a46df2a0f7f5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1901 s=16 bp=19 qp=1 pf=0 fnv=fd2a46df2a0f7f5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1902 s=16 bp=19 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1903 s=16 bp=19 qp=3 pf=0 fnv=6b98b2abbc41fcf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1904 s=16 bp=19 qp=4 pf=0 fnv=ea7d85ea2eba2c93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1905 s=16 bp=19 qp=5 pf=0 fnv=ee0ea19053d2b6fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1906 s=16 bp=19 qp=6 pf=0 fnv=7c2994223730f98b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1907 s=16 bp=19 qp=7 pf=0 fnv=5f212950c001ab1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1908 s=16 bp=19 qp=8 pf=0 fnv=e85931dc1659a79b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1909 s=16 bp=19 qp=9 pf=0 fnv=90c6daa0a7ed73eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1910 s=16 bp=20 qp=0 pf=0 fnv=ff73cb12a0bf5373 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1911 s=16 bp=20 qp=1 pf=0 fnv=3a397e7c8442dad7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1912 s=16 bp=20 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1913 s=16 bp=20 qp=3 pf=0 fnv=37bf243973eb41eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1914 s=16 bp=20 qp=4 pf=0 fnv=d3ce017ba9c90cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1915 s=16 bp=20 qp=5 pf=0 fnv=0b6d310a68a4d86f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1916 s=16 bp=20 qp=6 pf=0 fnv=faacc9dad0b408c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1917 s=16 bp=20 qp=7 pf=0 fnv=32fc475f0a3d153b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1918 s=16 bp=20 qp=8 pf=0 fnv=9a021a4d6703d1a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1919 s=16 bp=20 qp=9 pf=0 fnv=6165401477d304e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1920 s=16 bp=21 qp=0 pf=0 fnv=0f3bcf78795c4a23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1921 s=16 bp=21 qp=1 pf=0 fnv=48083819673ac923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1922 s=16 bp=21 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1923 s=16 bp=21 qp=3 pf=0 fnv=4afa00072805d323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1924 s=16 bp=21 qp=4 pf=0 fnv=2b13b14478ef2ca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1925 s=16 bp=21 qp=5 pf=0 fnv=0f3bcf78795c4a23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1926 s=16 bp=21 qp=6 pf=0 fnv=74b522997c0d71c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1927 s=16 bp=21 qp=7 pf=0 fnv=0f3bcf78795c4a23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1928 s=16 bp=21 qp=8 pf=0 fnv=c42dea6b6636aa43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1929 s=16 bp=21 qp=9 pf=0 fnv=03f618259152ca23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1930 s=16 bp=22 qp=0 pf=0 fnv=edca4cb1925d7433 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1931 s=16 bp=22 qp=1 pf=0 fnv=b3b151fe297d5fcb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1932 s=16 bp=22 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1933 s=16 bp=22 qp=3 pf=0 fnv=6f109f5d6271007b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1934 s=16 bp=22 qp=4 pf=0 fnv=04489bab07664203 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1935 s=16 bp=22 qp=5 pf=0 fnv=5820576f198fcec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1936 s=16 bp=22 qp=6 pf=0 fnv=6982823a96817b03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1937 s=16 bp=22 qp=7 pf=0 fnv=1640a80852b0824b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1938 s=16 bp=22 qp=8 pf=0 fnv=5305db9026deebf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1939 s=16 bp=22 qp=9 pf=0 fnv=cd539a37570b70f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1940 s=16 bp=23 qp=0 pf=0 fnv=758c2ee03975943b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1941 s=16 bp=23 qp=1 pf=0 fnv=c5e75f69bacf71d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1942 s=16 bp=23 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1943 s=16 bp=23 qp=3 pf=0 fnv=70581c06d1ecac33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1944 s=16 bp=23 qp=4 pf=0 fnv=76231281b0e58f43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1945 s=16 bp=23 qp=5 pf=0 fnv=b884e7274f2c6c83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1946 s=16 bp=23 qp=6 pf=0 fnv=49dd5efb836228c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1947 s=16 bp=23 qp=7 pf=0 fnv=d66e24dc0c7dd603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1948 s=16 bp=23 qp=8 pf=0 fnv=63a92210919a4103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1949 s=16 bp=23 qp=9 pf=0 fnv=666fceea3b6c4633 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1950 s=16 bp=24 qp=0 pf=0 fnv=f9d08faf60ebadd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1951 s=16 bp=24 qp=1 pf=0 fnv=61ffaa037ac940c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1952 s=16 bp=24 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1953 s=16 bp=24 qp=3 pf=0 fnv=d59abd4e47acd8cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1954 s=16 bp=24 qp=4 pf=0 fnv=6666c7562c413733 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1955 s=16 bp=24 qp=5 pf=0 fnv=f9d08faf60ebadd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1956 s=16 bp=24 qp=6 pf=0 fnv=86165a741a8fd3b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1957 s=16 bp=24 qp=7 pf=0 fnv=c07dabe3de5ce77b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1958 s=16 bp=24 qp=8 pf=0 fnv=029ad3cb169ea83b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1959 s=16 bp=24 qp=9 pf=0 fnv=cbb369015b9bf65b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1960 s=16 bp=25 qp=0 pf=0 fnv=5e5e46a1f02934c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1961 s=16 bp=25 qp=1 pf=0 fnv=5e5e46a1f02934c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1962 s=16 bp=25 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1963 s=16 bp=25 qp=3 pf=0 fnv=76655b10b57f2b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1964 s=16 bp=25 qp=4 pf=0 fnv=34677088f5117103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1965 s=16 bp=25 qp=5 pf=0 fnv=0a79868a16b2d663 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1966 s=16 bp=25 qp=6 pf=0 fnv=6c8ff02c7bcbe903 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1967 s=16 bp=25 qp=7 pf=0 fnv=213b971903d5a823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1968 s=16 bp=25 qp=8 pf=0 fnv=bed31019f30ac9c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1969 s=16 bp=25 qp=9 pf=0 fnv=13dc4f33327f3683 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1970 s=16 bp=26 qp=0 pf=0 fnv=c7fee9526cc05e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1971 s=16 bp=26 qp=1 pf=0 fnv=c7fee9526cc05e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1972 s=16 bp=26 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1973 s=16 bp=26 qp=3 pf=0 fnv=9bb5d4d912cd2a2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1974 s=16 bp=26 qp=4 pf=0 fnv=35ce646d6fa3d7d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1975 s=16 bp=26 qp=5 pf=0 fnv=4184fef89fe7a563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1976 s=16 bp=26 qp=6 pf=0 fnv=115dc70a9eea0bfb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1977 s=16 bp=26 qp=7 pf=0 fnv=73ccd01fb3885abb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1978 s=16 bp=26 qp=8 pf=0 fnv=567783b0339b1b1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1979 s=16 bp=26 qp=9 pf=0 fnv=75780eae3e681233 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1980 s=16 bp=27 qp=0 pf=0 fnv=93985137bbb84923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1981 s=16 bp=27 qp=1 pf=0 fnv=99aa0420a2076893 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1982 s=16 bp=27 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1983 s=16 bp=27 qp=3 pf=0 fnv=ee9eb0a1be94eb13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1984 s=16 bp=27 qp=4 pf=0 fnv=6f14be4fc5cdfbc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1985 s=16 bp=27 qp=5 pf=0 fnv=4b637abb428ba633 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1986 s=16 bp=27 qp=6 pf=0 fnv=d1f8aef6995a5903 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1987 s=16 bp=27 qp=7 pf=0 fnv=1e5c43582c1bab43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1988 s=16 bp=27 qp=8 pf=0 fnv=eda0e64a7f8e3a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1989 s=16 bp=27 qp=9 pf=0 fnv=31624adfbe8e62d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1990 s=16 bp=28 qp=0 pf=0 fnv=82da3f2e401869e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1991 s=16 bp=28 qp=1 pf=0 fnv=dc52c893fa0fe603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1992 s=16 bp=28 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1993 s=16 bp=28 qp=3 pf=0 fnv=fedb2ea9528b890b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1994 s=16 bp=28 qp=4 pf=0 fnv=f5a9520d4ac3ca73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1995 s=16 bp=28 qp=5 pf=0 fnv=dfc492f9b575c0ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1996 s=16 bp=28 qp=6 pf=0 fnv=92f112860558930b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1997 s=16 bp=28 qp=7 pf=0 fnv=e8c040586fa12a7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1998 s=16 bp=28 qp=8 pf=0 fnv=a87186142ef5436b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=1999 s=16 bp=28 qp=9 pf=0 fnv=7eaa9f76245ac293 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2000 s=16 bp=29 qp=0 pf=0 fnv=308136f7c9e862a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2001 s=16 bp=29 qp=1 pf=0 fnv=6420a59498b8da23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2002 s=16 bp=29 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2003 s=16 bp=29 qp=3 pf=0 fnv=586a22c7cd4ed9e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2004 s=16 bp=29 qp=4 pf=0 fnv=af8c30d123771153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2005 s=16 bp=29 qp=5 pf=0 fnv=ef3435171068b6e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2006 s=16 bp=29 qp=6 pf=0 fnv=177ab1f300816973 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2007 s=16 bp=29 qp=7 pf=0 fnv=fc062850a79ffcf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2008 s=16 bp=29 qp=8 pf=0 fnv=dda1043917719243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2009 s=16 bp=29 qp=9 pf=0 fnv=9bd88ab2de0b6d13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2010 s=16 bp=30 qp=0 pf=0 fnv=abfed689e8895103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2011 s=16 bp=30 qp=1 pf=0 fnv=c2f85fc4b083c05a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2012 s=16 bp=30 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2013 s=16 bp=30 qp=3 pf=0 fnv=8211e4f738e717c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2014 s=16 bp=30 qp=4 pf=0 fnv=dd4653330b016aa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2015 s=16 bp=30 qp=5 pf=0 fnv=c2f85fc4b083c05a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2016 s=16 bp=30 qp=6 pf=0 fnv=446cc1ad58f4999f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2017 s=16 bp=30 qp=7 pf=0 fnv=0c12874e7700d3df b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2018 s=16 bp=30 qp=8 pf=0 fnv=3cbe1f88a92aaf2e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2019 s=16 bp=30 qp=9 pf=0 fnv=e82e79ce5fe2ba67 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2020 s=16 bp=31 qp=0 pf=0 fnv=ffc8fd0e55e3151b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2021 s=16 bp=31 qp=1 pf=0 fnv=016456377947402b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2022 s=16 bp=31 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2023 s=16 bp=31 qp=3 pf=0 fnv=85d312c89d5f312b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2024 s=16 bp=31 qp=4 pf=0 fnv=41302d97aba21e4b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2025 s=16 bp=31 qp=5 pf=0 fnv=9a393762db7d2153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2026 s=16 bp=31 qp=6 pf=0 fnv=d57ec295a644e273 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2027 s=16 bp=31 qp=7 pf=0 fnv=dfb2c849ee11e86b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2028 s=16 bp=31 qp=8 pf=0 fnv=58e2c5be589807fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2029 s=16 bp=31 qp=9 pf=0 fnv=6a71d163aacf34b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2030 s=16 bp=32 qp=0 pf=0 fnv=354eb90926424ecb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2031 s=16 bp=32 qp=1 pf=0 fnv=354eb90926424ecb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2032 s=16 bp=32 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2033 s=16 bp=32 qp=3 pf=0 fnv=7c40a5ac1296e12f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2034 s=16 bp=32 qp=4 pf=0 fnv=d3423fbc6b568c3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2035 s=16 bp=32 qp=5 pf=0 fnv=930bbf197942eb0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2036 s=16 bp=32 qp=6 pf=0 fnv=f452a1ab78b7dab3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2037 s=16 bp=32 qp=7 pf=0 fnv=c7404d2173c491d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2038 s=16 bp=32 qp=8 pf=0 fnv=1c3a352a02f8197f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2039 s=16 bp=32 qp=9 pf=0 fnv=a9688b9ae9cd3d47 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2040 s=16 bp=33 qp=0 pf=0 fnv=d8b6ab6d53b94563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2041 s=16 bp=33 qp=1 pf=0 fnv=d8b6ab6d53b94563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2042 s=16 bp=33 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2043 s=16 bp=33 qp=3 pf=0 fnv=516da3a54d675d63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2044 s=16 bp=33 qp=4 pf=0 fnv=b1643647c63fd463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2045 s=16 bp=33 qp=5 pf=0 fnv=d778ba98d71e2a53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2046 s=16 bp=33 qp=6 pf=0 fnv=636f85b848b09e83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2047 s=16 bp=33 qp=7 pf=0 fnv=9f687b734eac8333 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2048 s=16 bp=33 qp=8 pf=0 fnv=e0e6e314cedf8bc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2049 s=16 bp=33 qp=9 pf=0 fnv=613349512a4bc4b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2050 s=16 bp=34 qp=0 pf=0 fnv=b2c8a797ff5f7ebf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2051 s=16 bp=34 qp=1 pf=0 fnv=cb5c83503b6c165f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2052 s=16 bp=34 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2053 s=16 bp=34 qp=3 pf=0 fnv=e0f20283a52ab457 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2054 s=16 bp=34 qp=4 pf=0 fnv=11f1cfbcd1e9595b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2055 s=16 bp=34 qp=5 pf=0 fnv=0c18adcb563c9b47 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2056 s=16 bp=34 qp=6 pf=0 fnv=d9f9e4e6ab09accf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2057 s=16 bp=34 qp=7 pf=0 fnv=7714e620c3aa2c84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2058 s=16 bp=34 qp=8 pf=0 fnv=d9f9e4e6ab09accf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2059 s=16 bp=34 qp=9 pf=0 fnv=24aa98d13d4af77b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2060 s=16 bp=35 qp=0 pf=0 fnv=4f63b91714505dc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2061 s=16 bp=35 qp=1 pf=0 fnv=bdf592f69c3a8cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2062 s=16 bp=35 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2063 s=16 bp=35 qp=3 pf=0 fnv=d239fce646a4a18b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2064 s=16 bp=35 qp=4 pf=0 fnv=b0e9ff4a34e2d75b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2065 s=16 bp=35 qp=5 pf=0 fnv=ba13cffe895c97e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2066 s=16 bp=35 qp=6 pf=0 fnv=bbf5f9202d996793 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2067 s=16 bp=35 qp=7 pf=0 fnv=b1739dc30cfd306b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2068 s=16 bp=35 qp=8 pf=0 fnv=b90a08319edd9e9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2069 s=16 bp=35 qp=9 pf=0 fnv=242a5c10c6a6f343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2070 s=16 bp=36 qp=0 pf=0 fnv=e1cc1b8a561828ed b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2071 s=16 bp=36 qp=1 pf=0 fnv=2fc895ec364d6ebb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2072 s=16 bp=36 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2073 s=16 bp=36 qp=3 pf=0 fnv=e690fbd5f3071ae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2074 s=16 bp=36 qp=4 pf=0 fnv=87ebdfa181e431b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2075 s=16 bp=36 qp=5 pf=0 fnv=daeaf8de10d69f07 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2076 s=16 bp=36 qp=6 pf=0 fnv=09c66cc1abbe6eab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2077 s=16 bp=36 qp=7 pf=0 fnv=6e286624b834a09b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2078 s=16 bp=36 qp=8 pf=0 fnv=65341a4713fee39f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2079 s=16 bp=36 qp=9 pf=0 fnv=0a3eabda5a0fe1e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2080 s=16 bp=37 qp=0 pf=0 fnv=164f2ab96a333923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2081 s=16 bp=37 qp=1 pf=0 fnv=eb75aeae319603a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2082 s=16 bp=37 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2083 s=16 bp=37 qp=3 pf=0 fnv=164f2ab96a333923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2084 s=16 bp=37 qp=4 pf=0 fnv=5a4477b308658e63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2085 s=16 bp=37 qp=5 pf=0 fnv=164f2ab96a333923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2086 s=16 bp=37 qp=6 pf=0 fnv=1fbef78d44e57ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2087 s=16 bp=37 qp=7 pf=0 fnv=7cb30d67250d6323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2088 s=16 bp=37 qp=8 pf=0 fnv=0f9471f4a7061563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2089 s=16 bp=37 qp=9 pf=0 fnv=164f2ab96a333923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2090 s=16 bp=38 qp=0 pf=0 fnv=6433f9465d7738b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2091 s=16 bp=38 qp=1 pf=0 fnv=e64fbef8054a8ec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2092 s=16 bp=38 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2093 s=16 bp=38 qp=3 pf=0 fnv=d3aeda3f8767b243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2094 s=16 bp=38 qp=4 pf=0 fnv=98fcb48b64c25833 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2095 s=16 bp=38 qp=5 pf=0 fnv=94d80a7ce0da5c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2096 s=16 bp=38 qp=6 pf=0 fnv=4ef4db107478a2c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2097 s=16 bp=38 qp=7 pf=0 fnv=dfa555b5acf21b03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2098 s=16 bp=38 qp=8 pf=0 fnv=20398abcd44396f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2099 s=16 bp=38 qp=9 pf=0 fnv=df4b29b734ffc543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2100 s=16 bp=39 qp=0 pf=0 fnv=9bde4cf377983d23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2101 s=16 bp=39 qp=1 pf=0 fnv=9bde4cf377983d23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2102 s=16 bp=39 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2103 s=16 bp=39 qp=3 pf=0 fnv=4eda30aba3b80983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2104 s=16 bp=39 qp=4 pf=0 fnv=ba503de18ef1eda3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2105 s=16 bp=39 qp=5 pf=0 fnv=e32db0c1bc66a983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2106 s=16 bp=39 qp=6 pf=0 fnv=34bf95b915d16323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2107 s=16 bp=39 qp=7 pf=0 fnv=dbaa218dd9be0863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2108 s=16 bp=39 qp=8 pf=0 fnv=3474339cd8b1a443 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2109 s=16 bp=39 qp=9 pf=0 fnv=3f2a8d2ad5476523 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2110 s=16 bp=40 qp=0 pf=0 fnv=91ae8fa38445ff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2111 s=16 bp=40 qp=1 pf=0 fnv=91ae8fa38445ff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2112 s=16 bp=40 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2113 s=16 bp=40 qp=3 pf=0 fnv=0581627a423aaf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2114 s=16 bp=40 qp=4 pf=0 fnv=e5ea5684730122f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2115 s=16 bp=40 qp=5 pf=0 fnv=f741616d32153923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2116 s=16 bp=40 qp=6 pf=0 fnv=164b5006d0f85863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2117 s=16 bp=40 qp=7 pf=0 fnv=38d31cfb8a6edc23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2118 s=16 bp=40 qp=8 pf=0 fnv=1278ea39d3591bd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2119 s=16 bp=40 qp=9 pf=0 fnv=48fb60b9268f1c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2120 s=16 bp=41 qp=0 pf=0 fnv=ea6b50091c5ca723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2121 s=16 bp=41 qp=1 pf=0 fnv=d3740105d05ceea3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2122 s=16 bp=41 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2123 s=16 bp=41 qp=3 pf=0 fnv=5a5afcf0b17a1323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2124 s=16 bp=41 qp=4 pf=0 fnv=73122e2af58e71a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2125 s=16 bp=41 qp=5 pf=0 fnv=5d1d7e0b28296163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2126 s=16 bp=41 qp=6 pf=0 fnv=ea6b50091c5ca723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2127 s=16 bp=41 qp=7 pf=0 fnv=ea6b50091c5ca723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2128 s=16 bp=41 qp=8 pf=0 fnv=3bc3a374f8d4f4a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2129 s=16 bp=41 qp=9 pf=0 fnv=ea6b50091c5ca723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2130 s=16 bp=42 qp=0 pf=0 fnv=ca61b9b6c74f80b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2131 s=16 bp=42 qp=1 pf=0 fnv=5d2755877f39c953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2132 s=16 bp=42 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2133 s=16 bp=42 qp=3 pf=0 fnv=fbe3b7141a70c183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2134 s=16 bp=42 qp=4 pf=0 fnv=ca6213f47cd502d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2135 s=16 bp=42 qp=5 pf=0 fnv=72209b88ea788853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2136 s=16 bp=42 qp=6 pf=0 fnv=512e6470b3c0a993 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2137 s=16 bp=42 qp=7 pf=0 fnv=839e40bcbc25b663 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2138 s=16 bp=42 qp=8 pf=0 fnv=76b405a69e34b6b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2139 s=16 bp=42 qp=9 pf=0 fnv=21183caa5882d773 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2140 s=16 bp=43 qp=0 pf=0 fnv=0d067cc794c91fc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2141 s=16 bp=43 qp=1 pf=0 fnv=94ef18b01e03ac83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2142 s=16 bp=43 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2143 s=16 bp=43 qp=3 pf=0 fnv=445df9b3c7d98e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2144 s=16 bp=43 qp=4 pf=0 fnv=fd731764b5cba4a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2145 s=16 bp=43 qp=5 pf=0 fnv=12e856e35d945d83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2146 s=16 bp=43 qp=6 pf=0 fnv=634918c502fb3ae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2147 s=16 bp=43 qp=7 pf=0 fnv=c731e4efb75d8163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2148 s=16 bp=43 qp=8 pf=0 fnv=8e77593e9b8d2303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2149 s=16 bp=43 qp=9 pf=0 fnv=cdad107ef2244a23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2150 s=16 bp=44 qp=0 pf=0 fnv=c7d87955adc5f863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2151 s=16 bp=44 qp=1 pf=0 fnv=94be3a10ac612c63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2152 s=16 bp=44 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2153 s=16 bp=44 qp=3 pf=0 fnv=4ba9dad2177da8c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2154 s=16 bp=44 qp=4 pf=0 fnv=a3d471cc6d542bb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2155 s=16 bp=44 qp=5 pf=0 fnv=bf6069a2e37504f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2156 s=16 bp=44 qp=6 pf=0 fnv=23f97467f64fb463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2157 s=16 bp=44 qp=7 pf=0 fnv=27c58e58254df1c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2158 s=16 bp=44 qp=8 pf=0 fnv=3ef85b1361e96513 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2159 s=16 bp=44 qp=9 pf=0 fnv=ef94d1750de1e0d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2160 s=16 bp=45 qp=0 pf=0 fnv=808d8776cce58323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2161 s=16 bp=45 qp=1 pf=0 fnv=3ddec33e9b8501f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2162 s=16 bp=45 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2163 s=16 bp=45 qp=3 pf=0 fnv=c83f54adb1ee2863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2164 s=16 bp=45 qp=4 pf=0 fnv=04985f02d8186f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2165 s=16 bp=45 qp=5 pf=0 fnv=06290344a17d4053 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2166 s=16 bp=45 qp=6 pf=0 fnv=75abfa10abc68e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2167 s=16 bp=45 qp=7 pf=0 fnv=36b8390fbd26a573 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2168 s=16 bp=45 qp=8 pf=0 fnv=2c2665dee8498043 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2169 s=16 bp=45 qp=9 pf=0 fnv=f90e197839bb08e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2170 s=16 bp=46 qp=0 pf=0 fnv=7db6e125160eb34f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2171 s=16 bp=46 qp=1 pf=0 fnv=7db6e125160eb34f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2172 s=16 bp=46 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2173 s=16 bp=46 qp=3 pf=0 fnv=2e5fe2e25e3b4ff3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2174 s=16 bp=46 qp=4 pf=0 fnv=71f33d4d12066b7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2175 s=16 bp=46 qp=5 pf=0 fnv=830ba4df06ddafdf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2176 s=16 bp=46 qp=6 pf=0 fnv=4f8a722b2d4f793b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2177 s=16 bp=46 qp=7 pf=0 fnv=1f71039f87d0a5ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2178 s=16 bp=46 qp=8 pf=0 fnv=22af3593b6e7563e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2179 s=16 bp=46 qp=9 pf=0 fnv=212f4b68c1b92528 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2180 s=16 bp=47 qp=0 pf=0 fnv=9672c3972fad8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2181 s=16 bp=47 qp=1 pf=0 fnv=9672c3972fad8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2182 s=16 bp=47 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2183 s=16 bp=47 qp=3 pf=0 fnv=b8686c89f1bc61cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2184 s=16 bp=47 qp=4 pf=0 fnv=4af0bf8e830bd303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2185 s=16 bp=47 qp=5 pf=0 fnv=92ec404353f9958b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2186 s=16 bp=47 qp=6 pf=0 fnv=626d4dd40c3e850b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2187 s=16 bp=47 qp=7 pf=0 fnv=626d4dd40c3e850b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2188 s=16 bp=47 qp=8 pf=0 fnv=d34e806b98872643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2189 s=16 bp=47 qp=9 pf=0 fnv=def78b7d824629eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2190 s=16 bp=48 qp=0 pf=0 fnv=99ca0d594f3d4737 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2191 s=16 bp=48 qp=1 pf=0 fnv=92158fcbecd130c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2192 s=16 bp=48 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2193 s=16 bp=48 qp=3 pf=0 fnv=8154d5dbf170cb8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2194 s=16 bp=48 qp=4 pf=0 fnv=f2c44822771e8cb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2195 s=16 bp=48 qp=5 pf=0 fnv=10f91dd776c4313f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2196 s=16 bp=48 qp=6 pf=0 fnv=0801cfab40860dfb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2197 s=16 bp=48 qp=7 pf=0 fnv=208c3eb499fb62e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2198 s=16 bp=48 qp=8 pf=0 fnv=11984e8fa4ccce5f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2199 s=16 bp=48 qp=9 pf=0 fnv=53239cda85bf8993 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2200 s=16 bp=49 qp=0 pf=0 fnv=e8fca0793b32efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2201 s=16 bp=49 qp=1 pf=0 fnv=e56c90657fa94523 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2202 s=16 bp=49 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2203 s=16 bp=49 qp=3 pf=0 fnv=3eea820d06192463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2204 s=16 bp=49 qp=4 pf=0 fnv=adf74349008607e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2205 s=16 bp=49 qp=5 pf=0 fnv=8edb84a57ecbaf83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2206 s=16 bp=49 qp=6 pf=0 fnv=4549f3931ae1b323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2207 s=16 bp=49 qp=7 pf=0 fnv=2dbe8557c5065df3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2208 s=16 bp=49 qp=8 pf=0 fnv=ca66af0f1512a1c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2209 s=16 bp=49 qp=9 pf=0 fnv=f132d58673e09983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2210 s=16 bp=50 qp=0 pf=0 fnv=378bc17b2ef7da75 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2211 s=16 bp=50 qp=1 pf=0 fnv=0184861454b336af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2212 s=16 bp=50 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2213 s=16 bp=50 qp=3 pf=0 fnv=6fb0f30c1957eae7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2214 s=16 bp=50 qp=4 pf=0 fnv=1de7cda1247c8343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2215 s=16 bp=50 qp=5 pf=0 fnv=0cfe1d618062471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2216 s=16 bp=50 qp=6 pf=0 fnv=628214f19f55a6f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2217 s=16 bp=50 qp=7 pf=0 fnv=430155b5b27494db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2218 s=16 bp=50 qp=8 pf=0 fnv=13b15cdea279095f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2219 s=16 bp=50 qp=9 pf=0 fnv=b71da8fe5c3759b7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2220 s=16 bp=51 qp=0 pf=0 fnv=8841152e45d8c103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2221 s=16 bp=51 qp=1 pf=0 fnv=ce8dac5a5a0319e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2222 s=16 bp=51 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2223 s=16 bp=51 qp=3 pf=0 fnv=d7365306fa7e572b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2224 s=16 bp=51 qp=4 pf=0 fnv=f212895e98398893 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2225 s=16 bp=51 qp=5 pf=0 fnv=141b1fc391b7f263 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2226 s=16 bp=51 qp=6 pf=0 fnv=2830de4cda8a1e5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2227 s=16 bp=51 qp=7 pf=0 fnv=88affbdbacc1c52b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2228 s=16 bp=51 qp=8 pf=0 fnv=a525a1f73ebacc43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2229 s=16 bp=51 qp=9 pf=0 fnv=ccaace35cf9ef21b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2230 s=16 bp=52 qp=0 pf=0 fnv=d9281e484a8e774f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2231 s=16 bp=52 qp=1 pf=0 fnv=f9648dad0fb57ee7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2232 s=16 bp=52 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2233 s=16 bp=52 qp=3 pf=0 fnv=896256b6869cc763 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2234 s=16 bp=52 qp=4 pf=0 fnv=ea779e88ff47fa5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2235 s=16 bp=52 qp=5 pf=0 fnv=0c1f475cca59161b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2236 s=16 bp=52 qp=6 pf=0 fnv=9f970cb17b86d85b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2237 s=16 bp=52 qp=7 pf=0 fnv=39bde993da92d363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2238 s=16 bp=52 qp=8 pf=0 fnv=72e8e8ed06798026 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2239 s=16 bp=52 qp=9 pf=0 fnv=be5c236d4b838844 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2240 s=16 bp=53 qp=0 pf=0 fnv=832697087dd85423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2241 s=16 bp=53 qp=1 pf=0 fnv=832697087dd85423 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2242 s=16 bp=53 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2243 s=16 bp=53 qp=3 pf=0 fnv=57fb1b84afcdf723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2244 s=16 bp=53 qp=4 pf=0 fnv=e7c3675d23634823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2245 s=16 bp=53 qp=5 pf=0 fnv=f984f1c832b00403 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2246 s=16 bp=53 qp=6 pf=0 fnv=5ed5bd5e14d13443 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2247 s=16 bp=53 qp=7 pf=0 fnv=74710e109a59f863 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2248 s=16 bp=53 qp=8 pf=0 fnv=9a9682990cb354c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2249 s=16 bp=53 qp=9 pf=0 fnv=829f1164832e5ce3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2250 s=16 bp=54 qp=0 pf=0 fnv=9ba59f7a677e7ed3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2251 s=16 bp=54 qp=1 pf=0 fnv=9ba59f7a677e7ed3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2252 s=16 bp=54 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2253 s=16 bp=54 qp=3 pf=0 fnv=39758b09316d4e1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2254 s=16 bp=54 qp=4 pf=0 fnv=8e26972142ec8c23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2255 s=16 bp=54 qp=5 pf=0 fnv=1b2ed1ac50625eb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2256 s=16 bp=54 qp=6 pf=0 fnv=cd64f7e53401b3d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2257 s=16 bp=54 qp=7 pf=0 fnv=d25ea9f1ba480e8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2258 s=16 bp=54 qp=8 pf=0 fnv=280cd69ebc11d933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2259 s=16 bp=54 qp=9 pf=0 fnv=86a414e442b282b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2260 s=16 bp=55 qp=0 pf=0 fnv=c067ed119f18ef63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2261 s=16 bp=55 qp=1 pf=0 fnv=1ea9b497765968d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2262 s=16 bp=55 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2263 s=16 bp=55 qp=3 pf=0 fnv=57fb0d93986c77d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2264 s=16 bp=55 qp=4 pf=0 fnv=91644e41c9d2bb83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2265 s=16 bp=55 qp=5 pf=0 fnv=ce35dc2c15c9db23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2266 s=16 bp=55 qp=6 pf=0 fnv=ea3a2f2b98798f43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2267 s=16 bp=55 qp=7 pf=0 fnv=e7b9aea38d227f03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2268 s=16 bp=55 qp=8 pf=0 fnv=0a866bcd17102083 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2269 s=16 bp=55 qp=9 pf=0 fnv=3e65e2d85baf3583 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2270 s=16 bp=56 qp=0 pf=0 fnv=162f30611c13de2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2271 s=16 bp=56 qp=1 pf=0 fnv=a7fcecf840dd7543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2272 s=16 bp=56 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2273 s=16 bp=56 qp=3 pf=0 fnv=6c85b3554b4c54eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2274 s=16 bp=56 qp=4 pf=0 fnv=542a4e96c87af933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2275 s=16 bp=56 qp=5 pf=0 fnv=55330fe625707723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2276 s=16 bp=56 qp=6 pf=0 fnv=935c47bd90c531a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2277 s=16 bp=56 qp=7 pf=0 fnv=7013e8bd006f6b1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2278 s=16 bp=56 qp=8 pf=0 fnv=3f9e266d4cb57f8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2279 s=16 bp=56 qp=9 pf=0 fnv=36333affc3a93063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2280 s=16 bp=57 qp=0 pf=0 fnv=ec65ddb9e32955a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2281 s=16 bp=57 qp=1 pf=0 fnv=06419b34b1546243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2282 s=16 bp=57 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2283 s=16 bp=57 qp=3 pf=0 fnv=889dc5ecbdac9323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2284 s=16 bp=57 qp=4 pf=0 fnv=6137cc6d352ed5c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2285 s=16 bp=57 qp=5 pf=0 fnv=bc28870d102a2723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2286 s=16 bp=57 qp=6 pf=0 fnv=4b837bf04b8f1543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2287 s=16 bp=57 qp=7 pf=0 fnv=bed614ab0ebdaaa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2288 s=16 bp=57 qp=8 pf=0 fnv=92d207903ef46243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2289 s=16 bp=57 qp=9 pf=0 fnv=76655b10b57f2b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2290 s=16 bp=58 qp=0 pf=0 fnv=965ac5fb6c2e73db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2291 s=16 bp=58 qp=1 pf=0 fnv=9d6341e78ffeba1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2292 s=16 bp=58 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2293 s=16 bp=58 qp=3 pf=0 fnv=84850818ce203acb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2294 s=16 bp=58 qp=4 pf=0 fnv=179e2104408ee1f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2295 s=16 bp=58 qp=5 pf=0 fnv=f9de86304726634b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2296 s=16 bp=58 qp=6 pf=0 fnv=646372e0854207f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2297 s=16 bp=58 qp=7 pf=0 fnv=714220609453419b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2298 s=16 bp=58 qp=8 pf=0 fnv=13ec6f8699b7781b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2299 s=16 bp=58 qp=9 pf=0 fnv=70f354bd97b2cf83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2300 s=16 bp=59 qp=0 pf=0 fnv=3337ed3c95f03c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2301 s=16 bp=59 qp=1 pf=0 fnv=001ec624cf56bf03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2302 s=16 bp=59 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2303 s=16 bp=59 qp=3 pf=0 fnv=40329b07ed15a533 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2304 s=16 bp=59 qp=4 pf=0 fnv=44b89f68fd00e4e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2305 s=16 bp=59 qp=5 pf=0 fnv=02459eb46ffcd8e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2306 s=16 bp=59 qp=6 pf=0 fnv=25fa9dfade12f0c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2307 s=16 bp=59 qp=7 pf=0 fnv=b83e4a99eaed5b03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2308 s=16 bp=59 qp=8 pf=0 fnv=415b2afe273b26c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2309 s=16 bp=59 qp=9 pf=0 fnv=ef2788d76548a8e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2310 s=16 bp=60 qp=0 pf=0 fnv=d93fcab7cf4b23b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2311 s=16 bp=60 qp=1 pf=0 fnv=43e532df39578543 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2312 s=16 bp=60 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2313 s=16 bp=60 qp=3 pf=0 fnv=c9b4691ddd6c0a8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2314 s=16 bp=60 qp=4 pf=0 fnv=5da466e7ac9b4e33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2315 s=16 bp=60 qp=5 pf=0 fnv=cd5aa8998f37e10b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2316 s=16 bp=60 qp=6 pf=0 fnv=4af228a19212cbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2317 s=16 bp=60 qp=7 pf=0 fnv=ac0607aab935bedb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2318 s=16 bp=60 qp=8 pf=0 fnv=611f7f08a20e4bdb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2319 s=16 bp=60 qp=9 pf=0 fnv=0fe903d2dcbd2513 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2320 s=16 bp=61 qp=0 pf=0 fnv=0678c28bad7bc1d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2321 s=16 bp=61 qp=1 pf=0 fnv=0678c28bad7bc1d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2322 s=16 bp=61 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2323 s=16 bp=61 qp=3 pf=0 fnv=b6558dc6b73aeb23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2324 s=16 bp=61 qp=4 pf=0 fnv=66ef6f78fda43413 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2325 s=16 bp=61 qp=5 pf=0 fnv=3d45005622a936a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2326 s=16 bp=61 qp=6 pf=0 fnv=d422e5d651c9fd83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2327 s=16 bp=61 qp=7 pf=0 fnv=ef8215b6aa56a2f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2328 s=16 bp=61 qp=8 pf=0 fnv=a66f6fcfbfe6cc53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2329 s=16 bp=61 qp=9 pf=0 fnv=108ad3c6c1fb25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2330 s=16 bp=62 qp=0 pf=0 fnv=e0f4c5e74b0c524b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2331 s=16 bp=62 qp=1 pf=0 fnv=cd120c38b5296a2f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2332 s=16 bp=62 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2333 s=16 bp=62 qp=3 pf=0 fnv=43454b76ba25fc93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2334 s=16 bp=62 qp=4 pf=0 fnv=77d4faf52d953063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2335 s=16 bp=62 qp=5 pf=0 fnv=99aa1c1c457daa73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2336 s=16 bp=62 qp=6 pf=0 fnv=e0f4c5e74b0c524b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2337 s=16 bp=62 qp=7 pf=0 fnv=f6b872517f06fadb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2338 s=16 bp=62 qp=8 pf=0 fnv=6c899c7243784e83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2339 s=16 bp=62 qp=9 pf=0 fnv=ebe38d0c16e5712f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2340 s=16 bp=63 qp=0 pf=0 fnv=970a39c49899ce17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2341 s=16 bp=63 qp=1 pf=0 fnv=35c1253f09083f43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2342 s=16 bp=63 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2343 s=16 bp=63 qp=3 pf=0 fnv=aa58de964a081243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2344 s=16 bp=63 qp=4 pf=0 fnv=939a9d41e994816b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2345 s=16 bp=63 qp=5 pf=0 fnv=70dec587fdd4281b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2346 s=16 bp=63 qp=6 pf=0 fnv=42562e4365f05f03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2347 s=16 bp=63 qp=7 pf=0 fnv=cc98dba30b68e4eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2348 s=16 bp=63 qp=8 pf=0 fnv=48c95cf3bcfb0d2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2349 s=16 bp=63 qp=9 pf=0 fnv=47a303ecdc1f0d6f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2350 s=16 bp=64 qp=0 pf=0 fnv=8befbbab558c4ea7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2351 s=16 bp=64 qp=1 pf=0 fnv=a33e4ec64c4c18d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2352 s=16 bp=64 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2353 s=16 bp=64 qp=3 pf=0 fnv=69d8e7756ad099c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2354 s=16 bp=64 qp=4 pf=0 fnv=5cb52aae9c4d0c3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2355 s=16 bp=64 qp=5 pf=0 fnv=4059d97ae86daef3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2356 s=16 bp=64 qp=6 pf=0 fnv=9c616eab9ca33b47 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2357 s=16 bp=64 qp=7 pf=0 fnv=211365b8333fe243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2358 s=16 bp=64 qp=8 pf=0 fnv=5f0db8bee60e497b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2359 s=16 bp=64 qp=9 pf=0 fnv=7c68972a3f5ba79b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2360 s=16 bp=65 qp=0 pf=0 fnv=21fb1e2367c244b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2361 s=16 bp=65 qp=1 pf=0 fnv=0d49caf8fde25d13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2362 s=16 bp=65 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2363 s=16 bp=65 qp=3 pf=0 fnv=ef4e073bb38ae723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2364 s=16 bp=65 qp=4 pf=0 fnv=0bd047de3175f523 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2365 s=16 bp=65 qp=5 pf=0 fnv=da1a75943adb3913 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2366 s=16 bp=65 qp=6 pf=0 fnv=4922ba2068492223 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2367 s=16 bp=65 qp=7 pf=0 fnv=a5957f0002169ff3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2368 s=16 bp=65 qp=8 pf=0 fnv=bff73d90073c9483 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2369 s=16 bp=65 qp=9 pf=0 fnv=e61898b56512f653 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2370 s=16 bp=66 qp=0 pf=0 fnv=fc222c21004a2b17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2371 s=16 bp=66 qp=1 pf=0 fnv=6f14b016e21dbeeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2372 s=16 bp=66 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2373 s=16 bp=66 qp=3 pf=0 fnv=80278cc6f68854e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2374 s=16 bp=66 qp=4 pf=0 fnv=cae971a825c6d84b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2375 s=16 bp=66 qp=5 pf=0 fnv=92c5e2315feeb253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2376 s=16 bp=66 qp=6 pf=0 fnv=d617666656c3cb30 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2377 s=16 bp=66 qp=7 pf=0 fnv=5ee4e937c575dbf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2378 s=16 bp=66 qp=8 pf=0 fnv=47e93e551a97cb8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2379 s=16 bp=66 qp=9 pf=0 fnv=fed45bb0348995c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2380 s=16 bp=67 qp=0 pf=0 fnv=a6264d262bbc549b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2381 s=16 bp=67 qp=1 pf=0 fnv=be0c754770f90d1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2382 s=16 bp=67 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2383 s=16 bp=67 qp=3 pf=0 fnv=667e056e73259c33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2384 s=16 bp=67 qp=4 pf=0 fnv=dd7734f5d8a2561b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2385 s=16 bp=67 qp=5 pf=0 fnv=bcd79d5089b25ae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2386 s=16 bp=67 qp=6 pf=0 fnv=e40081d6daf059db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2387 s=16 bp=67 qp=7 pf=0 fnv=c83b8f8c7e183d5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2388 s=16 bp=67 qp=8 pf=0 fnv=f6c3a8098fe3f45b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2389 s=16 bp=67 qp=9 pf=0 fnv=3462d3d76be7b833 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2390 s=16 bp=68 qp=0 pf=0 fnv=260d46625cca106b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2391 s=16 bp=68 qp=1 pf=0 fnv=4febedb6bb22cbd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2392 s=16 bp=68 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2393 s=16 bp=68 qp=3 pf=0 fnv=09658b7da477dbdb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2394 s=16 bp=68 qp=4 pf=0 fnv=f90466666a7a1de3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2395 s=16 bp=68 qp=5 pf=0 fnv=3e7443781b80afe5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2396 s=16 bp=68 qp=6 pf=0 fnv=43e8a35fb2374c93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2397 s=16 bp=68 qp=7 pf=0 fnv=7a570b2b15bf5f2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2398 s=16 bp=68 qp=8 pf=0 fnv=260d46625cca106b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2399 s=16 bp=68 qp=9 pf=0 fnv=9110953495b05133 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2400 s=16 bp=69 qp=0 pf=0 fnv=6a64b2e68239458b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2401 s=16 bp=69 qp=1 pf=0 fnv=a6da472a69abb46e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2402 s=16 bp=69 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2403 s=16 bp=69 qp=3 pf=0 fnv=77a628aece1cfac2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2404 s=16 bp=69 qp=4 pf=0 fnv=4196c778cedd2b0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2405 s=16 bp=69 qp=5 pf=0 fnv=e81f7c12afac4150 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2406 s=16 bp=69 qp=6 pf=0 fnv=dc0541ef794fc5c5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2407 s=16 bp=69 qp=7 pf=0 fnv=c380c203d549defc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2408 s=16 bp=69 qp=8 pf=0 fnv=d6c1953d297f13d0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2409 s=16 bp=69 qp=9 pf=0 fnv=bdb7280f3c11dc04 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2410 s=16 bp=70 qp=0 pf=0 fnv=f8ba07e8fe958982 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2411 s=16 bp=70 qp=1 pf=0 fnv=025c7cff80cbf119 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2412 s=16 bp=70 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2413 s=16 bp=70 qp=3 pf=0 fnv=60d62ea45c2e121a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2414 s=16 bp=70 qp=4 pf=0 fnv=cbe595c0ad0ac600 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2415 s=16 bp=70 qp=5 pf=0 fnv=25eb67326a4ad9cd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2416 s=16 bp=70 qp=6 pf=0 fnv=9947bfd1fe0a13a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2417 s=16 bp=70 qp=7 pf=0 fnv=79c88886791e62ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2418 s=16 bp=70 qp=8 pf=0 fnv=35cade2ef909df96 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2419 s=16 bp=70 qp=9 pf=0 fnv=b71d3547e63adf58 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2420 s=16 bp=71 qp=0 pf=0 fnv=a89c5753dcce52b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2421 s=16 bp=71 qp=1 pf=0 fnv=56e3669e076fe606 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2422 s=16 bp=71 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2423 s=16 bp=71 qp=3 pf=0 fnv=da12c5cce3658ebd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2424 s=16 bp=71 qp=4 pf=0 fnv=e9b63b6251e3ddfc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2425 s=16 bp=71 qp=5 pf=0 fnv=46b761ad3df7fad5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2426 s=16 bp=71 qp=6 pf=0 fnv=a0e19a7b0cf45ea1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2427 s=16 bp=71 qp=7 pf=0 fnv=86e8e82cc89aba0a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2428 s=16 bp=71 qp=8 pf=0 fnv=75ff425d344142ac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2429 s=16 bp=71 qp=9 pf=0 fnv=b33b462c844c8ffa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2430 s=16 bp=72 qp=0 pf=0 fnv=b10dac81a1ed545e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2431 s=16 bp=72 qp=1 pf=0 fnv=e409f8d7af9d35d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2432 s=16 bp=72 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2433 s=16 bp=72 qp=3 pf=0 fnv=b3395f07119f5169 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2434 s=16 bp=72 qp=4 pf=0 fnv=743a53cd000944a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2435 s=16 bp=72 qp=5 pf=0 fnv=964ce3f261713e80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2436 s=16 bp=72 qp=6 pf=0 fnv=680819f660cdb58c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2437 s=16 bp=72 qp=7 pf=0 fnv=eaa1a797e7e27c48 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2438 s=16 bp=72 qp=8 pf=0 fnv=048260d28618483e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2439 s=16 bp=72 qp=9 pf=0 fnv=809e7c9cbd4e541d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2440 s=16 bp=73 qp=0 pf=0 fnv=c698bda10768c36a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2441 s=16 bp=73 qp=1 pf=0 fnv=9f4b251a7e4651e5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2442 s=16 bp=73 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2443 s=16 bp=73 qp=3 pf=0 fnv=36ba55f8865e024a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2444 s=16 bp=73 qp=4 pf=0 fnv=d716e01d761b5aa7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2445 s=16 bp=73 qp=5 pf=0 fnv=9a4da027dfe1f2d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2446 s=16 bp=73 qp=6 pf=0 fnv=ce1e5b04d3d81dd9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2447 s=16 bp=73 qp=7 pf=0 fnv=1ce839d9014614e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2448 s=16 bp=73 qp=8 pf=0 fnv=c85fe08d19cf363f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2449 s=16 bp=73 qp=9 pf=0 fnv=a4a8ab1eeba47ef1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2450 s=16 bp=74 qp=0 pf=0 fnv=5cd1ce85faef7a84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2451 s=16 bp=74 qp=1 pf=0 fnv=b24ded59aa8cc813 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2452 s=16 bp=74 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2453 s=16 bp=74 qp=3 pf=0 fnv=a29efefff9dc93f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2454 s=16 bp=74 qp=4 pf=0 fnv=1764cbe3696cf145 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2455 s=16 bp=74 qp=5 pf=0 fnv=33da0a92af18e098 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2456 s=16 bp=74 qp=6 pf=0 fnv=3c9a159b7c290132 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2457 s=16 bp=74 qp=7 pf=0 fnv=29c5818687462717 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2458 s=16 bp=74 qp=8 pf=0 fnv=d3ee1091b2144025 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2459 s=16 bp=74 qp=9 pf=0 fnv=23b8fd6a6f5f87bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2460 s=16 bp=75 qp=0 pf=0 fnv=a90eb1632480e91e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2461 s=16 bp=75 qp=1 pf=0 fnv=e38ff1f3a22fc510 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2462 s=16 bp=75 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2463 s=16 bp=75 qp=3 pf=0 fnv=07dfec5940124b2d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2464 s=16 bp=75 qp=4 pf=0 fnv=486c6812fa0836f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2465 s=16 bp=75 qp=5 pf=0 fnv=011b276aa7fc589f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2466 s=16 bp=75 qp=6 pf=0 fnv=df36b3509d22c360 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2467 s=16 bp=75 qp=7 pf=0 fnv=5d5af6de3ffe675e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2468 s=16 bp=75 qp=8 pf=0 fnv=c57dbcd5f1bfe4cf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2469 s=16 bp=75 qp=9 pf=0 fnv=aed58a4cf36cddfe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2470 s=16 bp=76 qp=0 pf=0 fnv=67ae0a4c94131492 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2471 s=16 bp=76 qp=1 pf=0 fnv=8e031571347e081b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2472 s=16 bp=76 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2473 s=16 bp=76 qp=3 pf=0 fnv=3ea233baf11ede19 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2474 s=16 bp=76 qp=4 pf=0 fnv=e5e40e8d86052f0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2475 s=16 bp=76 qp=5 pf=0 fnv=6e9f76cc3db328cf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2476 s=16 bp=76 qp=6 pf=0 fnv=65aff348ee03f810 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2477 s=16 bp=76 qp=7 pf=0 fnv=b2e56c51c276af2e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2478 s=16 bp=76 qp=8 pf=0 fnv=37cc1dbd76845a3f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2479 s=16 bp=76 qp=9 pf=0 fnv=d9b7a1ff53aa00d1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2480 s=16 bp=77 qp=0 pf=0 fnv=e5864cd409e9e451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2481 s=16 bp=77 qp=1 pf=0 fnv=d0d99070d99338b9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2482 s=16 bp=77 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2483 s=16 bp=77 qp=3 pf=0 fnv=17850f7e1b13e5f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2484 s=16 bp=77 qp=4 pf=0 fnv=02132de12d185194 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2485 s=16 bp=77 qp=5 pf=0 fnv=41cc8418cfe3e469 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2486 s=16 bp=77 qp=6 pf=0 fnv=6fb273292db0e5f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2487 s=16 bp=77 qp=7 pf=0 fnv=73ed29fc39e71b14 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2488 s=16 bp=77 qp=8 pf=0 fnv=47693805ef9c2c80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2489 s=16 bp=77 qp=9 pf=0 fnv=9139ced2060aa48c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2490 s=16 bp=78 qp=0 pf=0 fnv=b7c5db3ba9c46b88 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2491 s=16 bp=78 qp=1 pf=0 fnv=f6557ee58c6ea46e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2492 s=16 bp=78 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2493 s=16 bp=78 qp=3 pf=0 fnv=c954d509b7c50eda b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2494 s=16 bp=78 qp=4 pf=0 fnv=82794d0a6146b398 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2495 s=16 bp=78 qp=5 pf=0 fnv=f775be08e335fd3d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2496 s=16 bp=78 qp=6 pf=0 fnv=68c0b79d37350dbe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2497 s=16 bp=78 qp=7 pf=0 fnv=19385d2bca011cac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2498 s=16 bp=78 qp=8 pf=0 fnv=0106944ac4e148fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2499 s=16 bp=78 qp=9 pf=0 fnv=91848d40e864a264 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2500 s=16 bp=79 qp=0 pf=0 fnv=81cb74b9a6689cc2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2501 s=16 bp=79 qp=1 pf=0 fnv=5b032489f7e8e0bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2502 s=16 bp=79 qp=2 pf=0 fnv=7c70ad243e1ca963 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2503 s=16 bp=79 qp=3 pf=0 fnv=27d94d0a5e409824 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2504 s=16 bp=79 qp=4 pf=0 fnv=e3174d592b7c89c8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2505 s=16 bp=79 qp=5 pf=0 fnv=872ce6e2b049091c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2506 s=16 bp=79 qp=6 pf=0 fnv=637a73523d0dcdde b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2507 s=16 bp=79 qp=7 pf=0 fnv=c0fb660a578a3adc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2508 s=16 bp=79 qp=8 pf=0 fnv=c8428775c7ce75b9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2509 s=16 bp=79 qp=9 pf=0 fnv=cdc7401c51bc2e54 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2510 s=16 dc=0 qp=0 pf=0 fnv=cc35d5ae1e8907f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2511 s=16 dc=1 qp=0 pf=0 fnv=e7de212b26ccec32 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2512 s=16 dc=-1 qp=0 pf=0 fnv=6bb69380ee8a600b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2513 s=16 dc=2047 qp=0 pf=0 fnv=93259276704b0f8d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2514 s=16 dc=-2048 qp=0 pf=0 fnv=1650ae63118e80de b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2515 s=16 dc=2048 qp=0 pf=0 fnv=80818365b485a6f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2516 s=16 dc=-2049 qp=0 pf=0 fnv=f1160e325725b71b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2517 s=16 dc=32767 qp=0 pf=0 fnv=89d02dcb9a13d91d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2518 s=16 dc=-32768 qp=0 pf=0 fnv=34dc08570db9e0fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2519 s=16 dc=12345 qp=0 pf=0 fnv=c4696821f4513673 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2520 s=16 dc=-12345 qp=0 pf=0 fnv=8e1bebb656fa7385 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2521 s=16 dc=16384 qp=0 pf=0 fnv=381b86204927793e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2522 s=16 dc=-16384 qp=0 pf=0 fnv=092b3e989561544a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2523 s=16 dc=4095 qp=0 pf=0 fnv=7bc60bff7d7a8190 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2524 s=16 dc=-4096 qp=0 pf=0 fnv=c5053350771936ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2525 s=16 dc=8192 qp=0 pf=0 fnv=dc92cbfebab52830 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2526 s=16 dc=-8192 qp=0 pf=0 fnv=ffa743d6f458d761 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2527 s=16 dc=16384 qp=0 pf=0 fnv=1c6b30fe241c06c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2528 s=16 dc=-16384 qp=0 pf=0 fnv=4737b0eafde654cd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2529 s=16 dc=32767 qp=0 pf=0 fnv=be35870fe2628244 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2530 s=16 dc=-32768 qp=0 pf=0 fnv=ecf29f2769c8a3dc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc c=2531 s=16 dc=4095 qp=0 pf=0 fnv=2bb5a0afcfe49eaf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2532 s=4 bp=65 qp=3 pf=1 fnv=76d55ecb27759564 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2533 s=8 bp=58 qp=9 pf=3 fnv=2aaa31f4037399a1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2534 s=1 bp=22 qp=3 pf=2 fnv=43853f03860ef9bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2535 s=3 bp=28 qp=6 pf=4 fnv=a9fe737c251f09c1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2536 s=64 bp=51 qp=4 pf=3 fnv=af920ad47a5da9d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2537 s=15 bp=34 qp=5 pf=2 fnv=a326209a96a2220f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2538 s=3 bp=76 qp=3 pf=1 fnv=5a1ec58922e60ff1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2539 s=31 bp=53 qp=1 pf=1 fnv=aff4a09feba704cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2540 s=128 bp=67 qp=8 pf=2 fnv=017c1944ad9011cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2541 s=33 bp=57 qp=1 pf=3 fnv=996efa0148cc8a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2542 s=0 bp=56 qp=8 pf=1 fnv=f1fdf1c4306e48c0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2543 s=127 bp=42 qp=6 pf=4 fnv=db0a09d8f44a7ce9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2544 s=7 bp=34 qp=1 pf=3 fnv=c515625fc65db18c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2545 s=127 bp=48 qp=5 pf=1 fnv=661e47bdf694cfaf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2546 s=15 bp=54 qp=4 pf=3 fnv=b4f0388fc443acad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2547 s=7 bp=24 qp=1 pf=2 fnv=3f0d544a2e1e48bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2548 s=15 bp=71 qp=1 pf=1 fnv=a4e81a72665a25c2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2549 s=15 bp=58 qp=7 pf=0 fnv=05169daef8a66fe6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2550 s=2 bp=25 qp=6 pf=2 fnv=70cf504b96e76f01 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2551 s=128 bp=15 qp=1 pf=1 fnv=6f36529ec29a54d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2552 s=256 bp=65 qp=0 pf=2 fnv=cfb1d74bb4edc323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2553 s=128 bp=11 qp=8 pf=4 fnv=15c13857dd458779 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2554 s=2 bp=22 qp=1 pf=2 fnv=c748d56a942cca89 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2555 s=127 bp=5 qp=7 pf=3 fnv=f55b5dce7fc11d0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2556 s=17 bp=63 qp=1 pf=0 fnv=35c1253f09083f43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2557 s=127 bp=73 qp=8 pf=2 fnv=158de8d59e455e65 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2558 s=4 bp=53 qp=7 pf=4 fnv=8866f052f8b697ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2559 s=15 bp=8 qp=3 pf=0 fnv=25162f0dbeef4c8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2560 s=15 bp=50 qp=5 pf=1 fnv=bdd7f98dbdae9f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2561 s=17 bp=28 qp=6 pf=3 fnv=97377562dc5496bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2562 s=64 bp=4 qp=3 pf=1 fnv=f2d88271c14747e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2563 s=32 bp=67 qp=5 pf=2 fnv=c7b60a3b14313db3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2564 s=4 bp=22 qp=6 pf=2 fnv=f0f1cd81bc5cb977 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2565 s=2 bp=49 qp=6 pf=4 fnv=f6d3c70f1a204ff4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2566 s=129 bp=47 qp=9 pf=4 fnv=b8727ffcfa5153c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2567 s=2 bp=20 qp=0 pf=3 fnv=5b0b61aed8611694 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2568 s=33 bp=25 qp=8 pf=1 fnv=cdb820e464561a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2569 s=3 bp=16 qp=0 pf=2 fnv=9a2b32fb970c2521 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2570 s=3 bp=55 qp=6 pf=0 fnv=c8170989392056d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2571 s=64 bp=28 qp=8 pf=1 fnv=5cdf22422ac33b6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2572 s=8 bp=19 qp=5 pf=4 fnv=130d7330c6c96bc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2573 s=16 bp=51 qp=3 pf=2 fnv=d7365306fa7e572b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2574 s=3 bp=4 qp=6 pf=2 fnv=c96fb50e8455c310 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2575 s=33 bp=36 qp=5 pf=0 fnv=c08ed35055e87212 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2576 s=256 bp=49 qp=3 pf=4 fnv=33be7bc2108f3ddd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2577 s=2 bp=56 qp=9 pf=4 fnv=5a8b07b235d4bd4b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2578 s=7 bp=49 qp=2 pf=2 fnv=bfa215040cd78553 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2579 s=2 bp=59 qp=2 pf=0 fnv=9a1d44a12e31abf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2580 s=7 bp=14 qp=2 pf=2 fnv=bfa215040cd78553 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2581 s=32 bp=12 qp=9 pf=1 fnv=9898c82b75b090e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2582 s=129 bp=7 qp=6 pf=3 fnv=82d21bee42d5a6a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2583 s=0 bp=66 qp=6 pf=2 fnv=bbe360c7973d66eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2584 s=7 bp=69 qp=3 pf=3 fnv=6a4cfb84256215a5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2585 s=7 bp=74 qp=2 pf=2 fnv=bfa215040cd78553 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2586 s=31 bp=7 qp=2 pf=0 fnv=73c8e6c1c284f5fa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2587 s=64 bp=38 qp=6 pf=0 fnv=ac2be7536765b001 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2588 s=256 bp=39 qp=0 pf=0 fnv=8fb98b52b7acb68a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2589 s=15 bp=48 qp=1 pf=4 fnv=2d6f5b175ab3b139 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2590 s=32 bp=71 qp=2 pf=2 fnv=ea22cdf7c77a75b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2591 s=128 bp=53 qp=3 pf=0 fnv=fc6151fbe7171bcd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2592 s=7 bp=66 qp=8 pf=2 fnv=2f1229bdcbcaaa48 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2593 s=129 bp=73 qp=8 pf=2 fnv=430e5f5ff964992f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2594 s=128 bp=7 qp=4 pf=3 fnv=3dca6ab233b772a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2595 s=3 bp=21 qp=2 pf=4 fnv=9a1d44a12e31abf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2596 s=64 bp=12 qp=2 pf=4 fnv=f9033973cb16e04d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2597 s=31 bp=48 qp=4 pf=1 fnv=849997c0a548bc8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2598 s=32 bp=66 qp=1 pf=2 fnv=50d90f39ccb9b37b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2599 s=64 bp=28 qp=6 pf=2 fnv=3f742fd8fe7044c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2600 s=15 bp=33 qp=5 pf=1 fnv=6fd580ca2ca50461 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2601 s=7 bp=4 qp=4 pf=3 fnv=c722b7cb67eb1987 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2602 s=32 bp=35 qp=9 pf=3 fnv=59467f189f83e103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2603 s=256 bp=47 qp=8 pf=1 fnv=6cc76b852a13a083 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2604 s=2 bp=24 qp=4 pf=4 fnv=25514565d83b70e1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2605 s=7 bp=46 qp=2 pf=0 fnv=bfa215040cd78553 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2606 s=8 bp=79 qp=2 pf=4 fnv=c2318a67e7993823 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2607 s=15 bp=67 qp=6 pf=3 fnv=c640fc320159abaa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2608 s=129 bp=55 qp=6 pf=1 fnv=c25ecc8dac53c793 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2609 s=127 bp=11 qp=4 pf=3 fnv=48f917638b6f930b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2610 s=1 bp=48 qp=9 pf=1 fnv=60fe32f9a1c6ab4f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2611 s=3 bp=57 qp=9 pf=0 fnv=ed7d6af231d84545 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2612 s=7 bp=73 qp=3 pf=1 fnv=6099de38803bad50 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2613 s=33 bp=50 qp=3 pf=1 fnv=9bfbee9e9707dfa7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2614 s=8 bp=22 qp=7 pf=0 fnv=e89c2125d69f434f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2615 s=1 bp=31 qp=6 pf=2 fnv=5356bc6d1499d15f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2616 s=129 bp=50 qp=6 pf=3 fnv=fb5b169665e3d40f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2617 s=17 bp=64 qp=7 pf=0 fnv=211365b8333fe243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2618 s=31 bp=22 qp=2 pf=1 fnv=ad82ceacdfd8e54b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2619 s=2 bp=74 qp=6 pf=4 fnv=93c0bb437847c772 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2620 s=4 bp=46 qp=3 pf=0 fnv=1ca894b5da15a1dc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2621 s=64 bp=49 qp=7 pf=1 fnv=6c4fb88911d3f533 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2622 s=64 bp=25 qp=5 pf=1 fnv=d1fb46f62d6bdca3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2623 s=17 bp=54 qp=3 pf=2 fnv=39758b09316d4e1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2624 s=64 bp=62 qp=2 pf=3 fnv=879baf8b430ae1a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2625 s=1 bp=29 qp=2 pf=0 fnv=dcc742ea76bd11e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2626 s=7 bp=73 qp=7 pf=2 fnv=627aa330fae08054 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2627 s=17 bp=27 qp=0 pf=3 fnv=93985137bbb84923 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2628 s=3 bp=66 qp=4 pf=2 fnv=af3ae23dccebd026 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2629 s=127 bp=35 qp=3 pf=3 fnv=09250d6b158c5c33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2630 s=1 bp=77 qp=7 pf=1 fnv=2536159ea7607399 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2631 s=8 bp=20 qp=8 pf=0 fnv=1dc7bd5fb6f643d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2632 s=33 bp=77 qp=9 pf=2 fnv=e787f2e502ef10fc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2633 s=8 bp=22 qp=0 pf=3 fnv=c3b25dd42efac1d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2634 s=0 bp=58 qp=4 pf=0 fnv=cd55ac698229331f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2635 s=32 bp=64 qp=4 pf=0 fnv=cfb8d4e615f78fe5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2636 s=64 bp=46 qp=9 pf=4 fnv=fa077daa9dddd452 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2637 s=4 bp=63 qp=9 pf=0 fnv=d08a830427494bb4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2638 s=32 bp=52 qp=8 pf=2 fnv=d5d9ba502f856056 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2639 s=17 bp=72 qp=8 pf=2 fnv=048260d28618483e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2640 s=127 bp=41 qp=8 pf=2 fnv=013c2f54eb822091 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2641 s=4 bp=32 qp=9 pf=3 fnv=75147a8aee1c15af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2642 s=64 bp=23 qp=1 pf=1 fnv=fb4ffe079a3ea513 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2643 s=31 bp=47 qp=9 pf=3 fnv=7d988da8ebc6b593 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2644 s=129 bp=67 qp=5 pf=1 fnv=e1bb749d1cdb7623 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2645 s=31 bp=17 qp=3 pf=0 fnv=58bb403fe06d937c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2646 s=7 bp=38 qp=8 pf=3 fnv=8189c1a1546e4125 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2647 s=16 bp=43 qp=6 pf=4 fnv=0230673e725711e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2648 s=1 bp=52 qp=3 pf=2 fnv=755215cfeedd6773 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2649 s=32 bp=36 qp=1 pf=4 fnv=4da6d119f9e710b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2650 s=0 bp=10 qp=6 pf=4 fnv=0741e218597e5227 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_put c=2651 s=129 bp=2 qp=7 pf=1 fnv=1c09240e92104c4a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2652 s=0 bp=69 qp=0 pf=0 fnv=bf1ecddcb4418427 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2653 s=2 bp=69 qp=1 pf=1 fnv=638047ed97e0f2a7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2654 s=4 bp=69 qp=2 pf=2 fnv=90385f614d221643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2655 s=8 bp=69 qp=3 pf=3 fnv=ade706f75de5d9d9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2656 s=16 bp=69 qp=4 pf=4 fnv=a6310616f61d625e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2657 s=31 bp=69 qp=5 pf=0 fnv=04f48d3dfd7220a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2658 s=33 bp=69 qp=6 pf=1 fnv=d5519d88a2f5cfd9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx c=2659 s=127 bp=69 qp=7 pf=2 fnv=ecdccaff5ec54e76 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
"#;

/// The 12 raw fixtures produced by `harness raw`:
/// `raw c=<n> s=<stride> bp=<block> qp=<quant> pf=<fill> block=<128B hex> quant=<64B hex> dst=<2048B hex>`.
const RAW_FIXTURES: &str = r#"raw c=0 s=16 bp=0 qp=0 pf=0 block=0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a508800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008800880088008805a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=1 s=16 bp=69 qp=0 pf=0 block=8fe5a295991824293362f641dd50981c17f78aa9618b4cad3b085ee025cc400f9f39723a295774b6436fc64b6db0e85627cd5ae8f19b9ce44bb72e24b51d9093afd14253b979c4d753009609fd33386537672a1b8110ec2f5b6afe9b4513e06bbfad12e04980148d6315667b8ddb884747c5fa4111e93c8f6b21ce47d5ac3098 quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5000000002009ffffbaaaffffffff0000d11a4ff4b33200000000f4420000ffffffffffffcbb70000a2282aad0000fffff66a00000000311e000000007ee7ffff7223deec00000aa3ffff0000300c00002dde2009000000000000ffffdff9ffffffff0000244bffff0000ffffffffffff8fff0000ffff68830000ffffffffffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=2 s=16 bp=1 qp=0 pf=0 block=0080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080 quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a500009113ffff0000ffff3bb67992ffff6bb9fffffffffffff774ffff000087764997ffffc999ffffffff0000ffff3111ffffffffffffffff000017770000ffffffff00000000ffff0000ffff00008550ffff7334ffffffff0000ffff00000000922fffffffffffffffff000000000000ffff188affffffff5dd40000ffffffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=3 s=16 bp=2 qp=1 pf=2 block=ff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7f quant=101013191a1a2a2c101319191a262b5b13191a1b28295b6019191b2829545dc51a1a28295456bfcb1a26295456b1c5d12a2b5b5dbfc5dbe82c5b60c5cbd1e8f6 dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5ffffffff0000ffffffff6883ffff00000000000000000000ffff3111bfff8ff5000000009ccfffff0000ffffffffffff788a19910000a007ffffffff4445ffffffffffffffffffffffff0000ffff00000000cbb90000ffff0000bbbfeccaffffffffffff000000000000ffff0000366fffff5dd400004ffcfffff779ffffffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=4 s=17 bp=69 qp=6 pf=1 block=f6dedd4998c117588a9661944c223bf95e1d25e540549fba72c7298074cb4380c6286de9e83b276e5a15f1e49c994be82ea1b5769018af924220b9e2c42c53519626fdac388a37482a888199ec245bdbfe5845ace030bfae12ed4929142263a666d88d9488ac47e6faee11b23cc46bd2ce44d585309dcf0ee22dd95364ab737f quant=69783bd1c0b84afad70cc4a6e924229ef14b1022845e3f6f3ce918d3973636b34e59df118570fe9d5ba33746bea625dd86c4de483bb14b410ba8e7bfcfa5fd64 dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a50000ffffffff00000000ffffdff1ffffffff0000877dffff7552ffffffffffffdaad0000000000000000ffff1cc10000c445ffffffffffffffffffffffff000000006aa60000dcc3255cffff00000000366148870000ffffb666a33fffffffffb77300000000ffff877affff3ddd8775ffff000000000000ffff0000ffffffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=5 s=2 bp=3 qp=0 pf=0 block=0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff0100ffff quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5f77ff77f2880d77f3880c77f388018804880b77f2880e77f2880f77f18805a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=6 s=0 bp=69 qp=0 pf=0 block=b0264f0a62f3595be40cf372b69b9d5f585cd7b34abf21260c09fb301e72e5b200475f8e3208e949348a03b086152d6fa886e7b91a6eb1e65c300b10ee2575b450bb6f560291791c849b13715643bda2f884f783ea10410bac6b1bf3be0d055aa0837f62d28d09d3d44023b626254dfa48570712baa7d193fcba2bda8e2995a3 quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a500000000ffffffffffff0000ffff0ff35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=7 s=128 bp=71 qp=1 pf=3 block=0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f quant=101013191a1a2a2c101319191a262b5b13191a1b28295b6019191b2829545dc51a1a28295456bfcb1a26295456b1c5d12a2b5b5dbfc5dbe82c5b60c5cbd1e8f6 dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5ffff0000077a00000000ffff00000000529b8982542aa391a64acde1c81887e53a6551337cd4ab250eff157b70910ff6226c19fda4c3b33a76405d3d181f97170a50e1ffcc97bbf0deaea548c0611f6af2b0a95bf4f0c36746eaedbc68f9a70dda2e71301c6fcbbfae9235ba10862f22c269399e44b2d31816487d60b8a7b7c7f00f0000dff00000ffffffffffffffff9296c9c49407e34de6590d28082ac7457ac891bdbc59eb694ef65589b0ca4f5e623759cfe4f0f306b61f9d135880d7874a83211a0c6dfb441e76e5e600eb5fe2324ce9bd346e034486992d23a8aae78d1a32b1da5c940b24ee2975e8505f6faa02d57990847f130556c7bd56f8a8f757000000000000ffff00008330ffffffffd2d10947d424234a26a94dae487b07e6ba6bd187fc1e2bee8e2d95d7f0438f06a24299e1245e3313f63edd29982117388af661744c823bd95e7d25c540b49f9a72272960742b4360c6886dc9e89b274e5a75f1c49cf94bc82e01b5569078af724280b9c2c48c53319686fd8c38ea372800007bb900000000aff8ffffa66db777124d49091482638666388d74880c47c6fa4e11923c246bb2cea4d56530fdcfeee28dd933640b735f369e1d80d8025728caa9a10e8cd77bad9ec465e380bddf92b2426942b42883bc06b8adaf28cd674e9af831efdc9e8bac6e18f504d0d1ef7a826bf93404da939dd6853d03786b7738ffff0000ffff000000000000000000005208890b541fa302a607cd7ac8dd87e63a7251dc7c69abb60e5c153470f60f17221919c6a4f8b3eb763d5d16182497580a9de1e8cc6cbbc1de4ba541c0061fcbf29da964f465c3584627edd5683ea78edabb71591c84cbd0ae6f35f3106b2fc3c29639e74467d34916c57db9b82cb78800003334d440ffff0000ffff5445ffff9203c94d94fce3bee6160dc108efc7467ad59166bceeebfa4e535542b02f4f7f62e45998e425f3b7b61c9dec5885d7c84ad021030c42fb151e13e5df00905f433239e9c634e3033586d62d3ca8efe70e1abfb1035ca90b35ee06752150446f4b020279d9843413365644bdaff82df718e990ffff0000ffffffffffff00000000d23e09d0d41923bb26664d47484007e7ba78d130fcb32b7f8e8a9590f0a88f27a2ef99aa249333c4f63bdd02982617798a43615d4c573baa5e1a25be40599ffb7214296974a04351c6c56de2e8e027cf5a02f1ed9c0e4bd92edeb58f905daf1342adb90bc44153629603fde5386f37e900000000f8850000d003ffff522c00005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=8 s=16 bp=5 qp=0 pf=0 block=3075000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a500000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=9 s=16 bp=68 qp=0 pf=0 block=0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003075 quant=1010101313132a2c1010131313262b2d1013131328292d3013131328292a2e31131328292a2b30651326292a2b2c62682a2b2d2e30626d742c2d30316568747b dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5155feddd0000ffff0000ffff2222faa0833affff0000ffff0000ffff00008cc5e996e33e8ee1000d0ff3811e3cc126693779699306633aa2d55d099da66cd886d886a66c099dd55d3aa206636993377926692cc1811e0ff3000d8ee1e33ee9968cc50000ffff0000ffff0000ffff833afaa02222ffff0000ffff0000eddd155f5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=10 s=15 bp=4 qp=5 pf=4 block=0083e886d08ab88ea0928896709a589e40a228a610aaf8ade0b1c8b5b0b998bd80c168c550c938cd20d108d5f0d8d8dcc0e0a8e490e878ec60f048f430f818fc0000e803d007b80ba00f88137017581b401f28231027f82ae02ec832b036983a803e68425046384a204e0852f055d859c05da86190657869606d487130751879 quant=000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5ffffffff00000000ffff00000000ffffffff2556ffffa2270000000000000000fff500004ffb0000e775ffff1ddb00000000ffff000000000000ffffffff499effff000000004ff500000000ffff0000ffffffff0000ffffffffffffffff0000ffffffffffff0000422f00000000000000005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw c=11 s=16 bp=76 qp=6 pf=0 block=e078bf561275491114ea63ce66e08dfc88f4478efa76119a3c8c6bface4cd5ed30e5cfb6e2b5d93b647373a736461d08d8ea57f0cad1a1168c3f7bf59e6c656b80a5df5ab26a694ab49083040660ad3728b567169a2031f7dc068bf46ec0f58cd0b9ef428293f93c044293e5d62d3d8b785377006a63c13b2ce29bf73e488552 quant=fca16353e72be55ef1356a728e72762e837147d75dc3056f5a6d57c1cbdf0dc92cdbbb027c0d72689a38eb55a439dd799f4f5287f95c2279890f02683b38b958 dst=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a500000000e44c00008662ffff000000000000ffff00000000ffffffffbffc00001cc10000c33d000024493dd9ffffe22bffffffff15560000ffff2ddcffffffffffffffffffff00000000ffff0000ffff0000ffff6668ffff033ad005ffffffff000000008bbeffffffff6eeab990ffffacc31bb6ffff0000ffffffff0000ffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
"#;

// ------------------------------------------------------------------ tests

/// The full 2660-case transcript must match the C oracle byte for byte.
#[test]
fn oracle_transcript() {
    let mut t = Transcript::new();
    run_all_cases(&mut t);
    let want: Vec<&str> = ORACLE_TRANSCRIPT.lines().collect();
    let got: Vec<&str> = t.out.lines().collect();
    assert_eq!(want.len(), got.len(), "transcript line count");
    for (i, (w, g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(w, g, "transcript mismatch at line {i}");
    }
    assert_eq!(got.len(), 2660, "case count");
}

fn parse_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

fn parse_i16_hex(s: &str) -> [i16; 64] {
    let bytes = parse_hex(s);
    assert_eq!(bytes.len(), 128, "block fixture size");
    let mut out = [0i16; 64];
    for (i, v) in out.iter_mut().enumerate() {
        *v = i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    }
    out
}

fn parse_u8_hex(s: &str) -> [u8; 64] {
    let bytes = parse_hex(s);
    assert_eq!(bytes.len(), 64, "quant fixture size");
    let mut out = [0u8; 64];
    out.copy_from_slice(&bytes);
    out
}

fn parse_u16_hex(s: &str) -> [u16; RAW_DST_SIZE] {
    let bytes = parse_hex(s);
    assert_eq!(bytes.len(), RAW_DST_SIZE * 2, "dst fixture size");
    let mut out = [0u16; RAW_DST_SIZE];
    for (i, v) in out.iter_mut().enumerate() {
        *v = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    }
    out
}

/// The 12 raw fixtures must match byte for byte (full destination buffer,
/// canaries included).
#[test]
fn raw_fixtures() {
    let mut ctx = HqxDspContext::default();
    ff_hqxdsp_init(&mut ctx);
    let lines: Vec<&str> = RAW_FIXTURES.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len(), 12, "raw fixture count");
    for (idx, line) in lines.iter().enumerate() {
        let mut fields: HashMap<&str, &str> = HashMap::new();
        for tok in line.split(' ') {
            if let Some((k, v)) = tok.split_once('=') {
                fields.insert(k, v);
            }
        }
        let stride: isize = fields["s"].parse().unwrap_or_else(|_| panic!("raw {idx}: bad stride"));
        let want = parse_u16_hex(fields["dst"]);
        let mut block = parse_i16_hex(fields["block"]);
        let quant = parse_u8_hex(fields["quant"]);
        let mut got = want;
        (ctx.idct_put)(&mut got[RAW_DST_OFF..], stride, &mut block, &quant);
        assert_eq!(
            got, want,
            "raw fixture {idx} mismatch (s={stride} bp={} qp={} pf={})",
            fields["bp"], fields["qp"], fields["pf"]
        );
    }
}

// ------------------------------------------------------- live FFmpeg oracle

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
/// and any binary whose `-version` mentions `rustmpeg`.
fn system_oracle(name: &str) -> Option<(PathBuf, String)> {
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
            if !is_rustmpeg(&v) {
                return Some((cand, v));
            }
        }
    }
    None
}

/// Read the single FATE `hqx422` packet from `tests/hqx/hqx422_packets.bin`
/// (`u32 count`, `count` x `u32 size`, payload).
fn hqx422_packet() -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("hqx")
        .join("hqx422_packets.bin");
    let blob = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(blob.len() >= 8, "packet blob too short");
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    assert_eq!(count, 1, "expected a single hqx422 packet");
    let size = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    assert!(8 + size <= blob.len(), "packet payload truncated");
    blob[8..8 + size].to_vec()
}

/// Packs the visible part of every plane (row-major, no stride padding),
/// matching the oracle's `rawvideo` muxer output.
fn pack_frame(f: &rustmpeg_util::AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            out.extend_from_slice(&plane[y * ls..y * ls + w]);
        }
    }
    out
}

/// Minimal AVI (RIFF) wrapping one raw HQX packet.  `libavformat/riff.c`
/// maps the video fourcc `CHQX` to `AV_CODEC_ID_HQX`, so the oracle's AVI
/// demuxer feeds the packet straight to the `hqx` decoder.
fn build_chqx_avi(pkt: &[u8], w: u32, h: u32) -> Vec<u8> {
    fn chunk(fourcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        if data.len() & 1 != 0 {
            out.push(0);
        }
        out
    }
    fn list(fourcc: &[u8; 4], subchunks: &[u8]) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(fourcc);
        data.extend_from_slice(subchunks);
        chunk(b"LIST", &data)
    }

    // avih (56 bytes)
    let mut avih = Vec::new();
    avih.extend_from_slice(&40_000u32.to_le_bytes()); // dwMicroSecPerFrame
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwMaxBytesPerSec
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwPaddingGranularity
    avih.extend_from_slice(&0x10u32.to_le_bytes()); // dwFlags AVIF_HASINDEX
    avih.extend_from_slice(&1u32.to_le_bytes()); // dwTotalFrames
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwInitialFrames
    avih.extend_from_slice(&1u32.to_le_bytes()); // dwStreams
    avih.extend_from_slice(&(pkt.len() as u32).to_le_bytes()); // dwSuggestedBufferSize
    avih.extend_from_slice(&w.to_le_bytes()); // dwWidth
    avih.extend_from_slice(&h.to_le_bytes()); // dwHeight
    avih.extend_from_slice(&[0u8; 16]); // dwReserved[4]

    // strh (56 bytes)
    let mut strh = Vec::new();
    strh.extend_from_slice(b"vids"); // fccType
    strh.extend_from_slice(b"CHQX"); // fccHandler
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwFlags
    strh.extend_from_slice(&0u16.to_le_bytes()); // wPriority
    strh.extend_from_slice(&0u16.to_le_bytes()); // wLanguage
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwInitialFrames
    strh.extend_from_slice(&1u32.to_le_bytes()); // dwScale
    strh.extend_from_slice(&25u32.to_le_bytes()); // dwRate
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwStart
    strh.extend_from_slice(&1u32.to_le_bytes()); // dwLength
    strh.extend_from_slice(&(pkt.len() as u32).to_le_bytes()); // dwSuggestedBufferSize
    strh.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // dwQuality
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwSampleSize
    strh.extend_from_slice(&0i16.to_le_bytes()); // rcFrame left
    strh.extend_from_slice(&0i16.to_le_bytes()); // rcFrame top
    strh.extend_from_slice(&(w as i16).to_le_bytes()); // rcFrame right
    strh.extend_from_slice(&(h as i16).to_le_bytes()); // rcFrame bottom

    // strf (40 bytes, BITMAPINFOHEADER)
    let mut strf = Vec::new();
    strf.extend_from_slice(&40u32.to_le_bytes()); // biSize
    strf.extend_from_slice(&(w as i32).to_le_bytes()); // biWidth
    strf.extend_from_slice(&(h as i32).to_le_bytes()); // biHeight
    strf.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    strf.extend_from_slice(&16u16.to_le_bytes()); // biBitCount
    strf.extend_from_slice(b"CHQX"); // biCompression
    strf.extend_from_slice(&(w * h * 2).to_le_bytes()); // biSizeImage
    strf.extend_from_slice(&0i32.to_le_bytes()); // biXPelsPerMeter
    strf.extend_from_slice(&0i32.to_le_bytes()); // biYPelsPerMeter
    strf.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    strf.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant

    let strl = list(b"strl", &[chunk(b"strh", &strh), chunk(b"strf", &strf)].concat());
    let hdrl = list(b"hdrl", &[chunk(b"avih", &avih), strl].concat());
    let movi = list(b"movi", &chunk(b"00dc", pkt));
    // idx1: offset of the 00dc chunk header relative to the 'movi' fourcc.
    let idx1 = chunk(
        b"idx1",
        &[
            b"00dc".as_slice(),
            &0x10u32.to_le_bytes(),
            &4u32.to_le_bytes(),
            &(pkt.len() as u32).to_le_bytes(),
        ]
        .concat(),
    );

    let mut body = Vec::new();
    body.extend_from_slice(b"AVI ");
    body.extend_from_slice(&hdrl);
    body.extend_from_slice(&movi);
    body.extend_from_slice(&idx1);

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Real-FFmpeg oracle validation (see module docs for why the CLI cannot
/// call `idct_put` directly and how the end-to-end HQX decode is used).
#[test]
fn system_ffmpeg_91_oracle() {
    use rustmpeg_codecs_video::HqxDecoder;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HQX;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::Decoder as _;
    use rustmpeg_util::AVPacket;

    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    if !version.contains("9.1") {
        eprintln!("oracle ffmpeg is not 9.1; skipping external oracle validation");
        return;
    }

    let decoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&decoders.stdout);
    assert!(
        decoders
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some("hqx")),
        "hqx decoder missing from oracle ffmpeg:\n{decoders}"
    );

    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        if !pv.contains("9.1") {
            eprintln!("oracle ffprobe is not 9.1");
        }
    }

    // End-to-end HQX decode of the FATE hqx422 sample.  A minimal AVI
    // (fourcc CHQX) wraps the raw packet so the oracle's AVI demuxer feeds
    // it to the native hqx decoder.
    let pkt = hqx422_packet();
    let dir = std::env::temp_dir().join(format!("rustmpeg_hqxdsp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi = dir.join("hqx422.avi");
    std::fs::write(&avi, build_chqx_avi(&pkt, 720, 576)).unwrap();

    let raw_c = dir.join("c.raw");
    let raw_simd = dir.join("simd.raw");
    for (flag, out) in [(&[][..], &raw_simd), (&["-cpuflags", "0"][..], &raw_c)] {
        let d = Command::new(&ffmpeg)
            .args(["-y", "-hide_banner", "-loglevel", "error"])
            .args(flag)
            .args(["-i"])
            .arg(&avi)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv422p16le"])
            .arg(out)
            .output()
            .expect("ffmpeg hqx decode");
        assert!(
            d.status.success(),
            "decode failed: {}",
            String::from_utf8_lossy(&d.stderr)
        );
    }
    let a = std::fs::read(&raw_c).unwrap();
    let b = std::fs::read(&raw_simd).unwrap();
    assert_eq!(a.len(), 720 * 576 * 4, "unexpected raw size {}", a.len());
    assert_eq!(
        a, b,
        "SIMD vs -cpuflags 0 decode of an HQX stream differ"
    );

    // This crate's HQX decoder (the sole consumer of the HQX IDCT family)
    // must reproduce the oracle's C-path output byte for byte.
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_HQX);
    par.width = 720;
    par.height = 576;
    let mut dec = HqxDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    let ours = pack_frame(
        &f,
        &[(0usize, 720 * 2, 576), (1, 720, 576), (2, 720, 576)],
    );
    assert_eq!(
        ours, a,
        "HqxDecoder vs ffmpeg -cpuflags 0 byte mismatch ({} vs {} bytes)",
        ours.len(),
        a.len()
    );
    eprintln!(
        "HQX round trip: {} bytes, HqxDecoder == ffmpeg C path == SIMD path",
        a.len()
    );

    let _ = std::fs::remove_dir_all(&dir);
}
