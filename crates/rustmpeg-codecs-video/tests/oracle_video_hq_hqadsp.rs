//! Oracle tests for `rustmpeg_codecs_video::hq_hqadsp` — literal port of
//! `libavcodec/hq_hqadsp.c` + `libavcodec/hq_hqadsp.h` (FFmpeg release/9.1),
//! the Canopus HQ/HQA variant of the AAN IDCT.
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).** The fixtures were produced by
//!    compiling the *verbatim* release/9.1 `libavcodec/hq_hqadsp.c` (with
//!    the verbatim `hq_hqadsp.h` and only `libavutil/attributes.h`
//!    (`av_cold`) / `libavutil/common.h` (`av_clip_uint8_c`) stubbed) into
//!    a standalone C harness with `gcc -O2 -fwrapv`. The harness runs 1103
//!    deterministic cases:
//!    * `idct_row`: 24 block patterns (all-zero / all-`i16::MIN` /
//!      all-`i16::MAX` / checkerboard / ramp / single-nonzero at each of
//!      the 8 positions with `±30000` / 2 LCG-random / alternating
//!      `MIN`/`MAX`), a full 65536-value DC sweep aggregated into one
//!      digest, and 12 edge DC values.
//!    * `idct_col`: the same 24 patterns placed on the strided column,
//!      a 65536-value DC sweep, and the 12 edge DC values.
//!    * `hq_idct_put`: 136 block patterns (the 24 above plus
//!      single-nonzero at each of the 64 positions with `±30000`) across
//!      strides 4..=64, 5 pixel fills, pattern x fill sweeps, a 120-case
//!      hash sweep, and 6 context-dispatch cases through `ff_hqdsp_init`.
//!      Each case prints a `<kind> <label> fnv=<FNV-1a 64> [bfnv=<FNV-1a 64>]
//!      b0=<first 8 bytes> last=<last 8 bytes>` digest line, hashing the
//!      WHOLE destination buffer (canaries included) plus the transformed
//!      block, so stray writes are caught. The Rust test replays the exact
//!      same battery and compares line by line.
//!
//! 2. **Live FFmpeg 9.1 oracle (runs when a system `ffmpeg` is on `PATH`).**
//!    Walks `PATH`, skipping binaries whose `-version` mentions
//!    `rustmpeg` (the workspace's own CLI can shadow the system one).
//!    These kernels are internal DSP building blocks: the `ffmpeg` /
//!    `ffprobe` CLI exposes no surface that calls `hq_idct_put` directly
//!    (HQ/HQA is decode-only with no native encoder), so a differential
//!    CLI comparison of the kernel itself is impossible. The live oracle
//!    therefore validates the oracle build itself: version 9.1, presence
//!    of the `hq_hqa` decoder (the only consumer of this kernel), the
//!    `-cpuflags 0` C-path flag, and a functional end-to-end HQ sample
//!    decode (a minimal AVI wrapped around the FATE `hq_packets.bin`
//!    fixtures, compared against the stored `hq_frames.md5`).
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -I stub -I . -o harness harness.c   # harness.c
//!                                                     # #includes the
//!                                                     # verbatim FFmpeg
//!                                                     # sources
//! ./harness      > transcript.txt                     # 1103 digest lines
//! ./harness raw  > raw.txt                            # KAT vectors
//! ```
//! then paste the two files into the constants below.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::manual_is_multiple_of,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref,
    clippy::type_complexity
)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::hq_hqadsp::{
    ff_hqdsp_init, hq_idct_put, idct_col, idct_row, HqIdctPutFunc, HQDSPContext,
};
use rustmpeg_util::hashes::AvMd5;

/// Destination buffer size of the digest oracle (matches `DST_SIZE`).
const DST_SIZE: usize = 1024;
/// Work-region offset inside the destination buffer (`DST_OFF`).
const DST_OFF: usize = 16;

const STRIDES14: [usize; 14] = [4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 64];
const STRIDES5: [usize; 5] = [8, 16, 17, 33, 64];
const EDGE12: [i16; 12] = [
    0, 1, -1, 255, 256, 257, 32767, -32768, 12345, -12345, 16384, -16384,
];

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

/// FNV-1a 64, as in the C harness.
fn fnv1a(p: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

/// FNV-1a 64 continuation, as in the C harness's `fnv1a_update`.
fn fnv1a_update(mut h: u64, p: &[u8]) -> u64 {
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

/// Little-endian byte view of an `int16_t` block (the C harness hashes the
/// native-endian bytes; the oracle host is little-endian).
fn i16_le_bytes(blk: &[i16]) -> Vec<u8> {
    let mut v = Vec::with_capacity(blk.len() * 2);
    for &x in blk {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

/// Block patterns 0..=23 (mirrors `make_row8` in the C harness).
fn make_row8(r: &mut [i16; 8], bp: i32, seed: u32) {
    r.fill(0);
    match bp {
        0 => {}
        1 => r.fill(i16::MIN),
        2 => r.fill(i16::MAX),
        3 => {
            for (i, v) in r.iter_mut().enumerate() {
                *v = if i & 1 != 0 { -1 } else { 1 };
            }
        }
        4 => {
            for (i, v) in r.iter_mut().enumerate() {
                *v = (i as i32 * 4096 - 32768) as i16;
            }
        }
        5..=12 => r[(bp - 5) as usize] = 30000,
        13..=20 => r[(bp - 13) as usize] = -30000,
        21 => fill_i16(r, seed),
        22 => fill_i16(r, seed ^ 0x5555_AAAA),
        23 => {
            for (i, v) in r.iter_mut().enumerate() {
                *v = if i & 1 != 0 { i16::MAX } else { i16::MIN };
            }
        }
        _ => unreachable!("row pattern {bp}"),
    }
}

/// 64-coefficient column: the row pattern lives at offsets 0,8,..,56
/// (mirrors `make_col64`).
fn make_col64(blk: &mut [i16; 64], bp: i32, seed: u32) {
    blk.fill(0);
    let mut col = [0i16; 8];
    make_row8(&mut col, bp, seed);
    for (k, &v) in col.iter().enumerate() {
        blk[k * 8] = v;
    }
}

/// Block patterns 0..=135 (mirrors `make_block64`).
fn make_block64(blk: &mut [i16; 64], bp: i32, seed: u32) {
    blk.fill(0);
    match bp {
        0 => {}
        1 => blk.fill(i16::MIN),
        2 => blk.fill(i16::MAX),
        3 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = if i & 1 != 0 { -1 } else { 1 };
            }
        }
        4 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = (i as i32 * 4096 - 32768) as i16;
            }
        }
        5..=68 => blk[(bp - 5) as usize] = 30000,
        69..=132 => blk[(bp - 69) as usize] = -30000,
        133 => fill_i16(blk, seed),
        134 => fill_i16(blk, seed ^ 0x5555_AAAA),
        135 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = if i & 1 != 0 { i16::MAX } else { i16::MIN };
            }
        }
        _ => unreachable!("block pattern {bp}"),
    }
}

/// dst buffer: leading canary 0xA5, work region 7*stride+8, trailing 0x5A.
fn prep_dst(dst: &mut [u8; DST_SIZE], stride: usize, pf: i32, seed: u32) {
    dst[..DST_OFF].fill(0xA5);
    let work = 7 * stride + 8;
    let w = &mut dst[DST_OFF..DST_OFF + work];
    match pf {
        0 => fill_u8(w, seed),
        1 => w.fill(0x00),
        2 => w.fill(0xFF),
        3 => w.fill(0x20),
        4 => {
            for (i, v) in w.iter_mut().enumerate() {
                *v = (i * 7) as u8;
            }
        }
        _ => unreachable!("pixel fill {pf}"),
    }
    dst[DST_OFF + work..].fill(0x5A);
}

/// Mirrors the C harness's `Transcript` / `run_*` / `emit_buf`.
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

    fn emit_buf(&mut self, kind: &str, label: &str, buf: &[u8]) {
        let b0 = hex(&buf[..8]);
        let last = hex(&buf[buf.len() - 8..]);
        writeln!(
            self.out,
            "{kind} {label} fnv={:016x} b0={b0} last={last}",
            fnv1a(buf)
        )
        .unwrap();
    }

    fn run_row(&mut self, bp: i32) {
        let c = self.case_no as u32;
        let mut r = [0i16; 8];
        make_row8(&mut r, bp, 0x1234_5678 ^ c);
        idct_row(&mut r);
        let bytes = i16_le_bytes(&r);
        let label = format!("c={} bp={}", self.case_no, bp);
        self.emit_buf("row", &label, &bytes);
        self.case_no += 1;
    }

    fn run_row_dc(&mut self, v: i16) {
        let mut r = [0i16; 8];
        r[0] = v;
        idct_row(&mut r);
        let bytes = i16_le_bytes(&r);
        let label = format!("c={} dc={}", self.case_no, v);
        self.emit_buf("row_dc", &label, &bytes);
        self.case_no += 1;
    }

    /// Full 65536-value sweep of `row[0]`, aggregated into one digest.
    fn run_row_sweep(&mut self) {
        let mut h: u64 = 1_469_598_103_934_665_603;
        let mut first = [0u8; 8];
        let mut last = [0u8; 8];
        for v in 0..65536u32 {
            let mut r = [0i16; 8];
            r[0] = v as u16 as i16;
            idct_row(&mut r);
            let bytes = i16_le_bytes(&r);
            if v == 0 {
                first.copy_from_slice(&bytes[..8]);
            }
            last.copy_from_slice(&bytes[8..]);
            h = fnv1a_update(h, &bytes);
        }
        writeln!(
            self.out,
            "row_sweep c={} fnv={:016x} b0={} last={}",
            self.case_no,
            h,
            hex(&first),
            hex(&last)
        )
        .unwrap();
        self.case_no += 1;
    }

    fn run_col(&mut self, bp: i32) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 64];
        make_col64(&mut blk, bp, 0x1234_5678 ^ c);
        idct_col(&mut blk);
        let bytes = i16_le_bytes(&blk);
        let label = format!("c={} bp={}", self.case_no, bp);
        self.emit_buf("col", &label, &bytes);
        self.case_no += 1;
    }

    fn run_col_dc(&mut self, v: i16) {
        let mut blk = [0i16; 64];
        blk[0] = v;
        idct_col(&mut blk);
        let bytes = i16_le_bytes(&blk);
        let label = format!("c={} dc={}", self.case_no, v);
        self.emit_buf("col_dc", &label, &bytes);
        self.case_no += 1;
    }

    /// Full 65536-value sweep of `block[0]`, aggregated into one digest.
    fn run_col_sweep(&mut self) {
        let mut h: u64 = 1_469_598_103_934_665_603;
        let mut first = [0u8; 8];
        let mut last = [0u8; 8];
        for v in 0..65536u32 {
            let mut blk = [0i16; 64];
            blk[0] = v as u16 as i16;
            idct_col(&mut blk);
            let bytes = i16_le_bytes(&blk);
            if v == 0 {
                first.copy_from_slice(&bytes[..8]);
            }
            last.copy_from_slice(&bytes[120..]);
            h = fnv1a_update(h, &bytes);
        }
        writeln!(
            self.out,
            "col_sweep c={} fnv={:016x} b0={} last={}",
            self.case_no,
            h,
            hex(&first),
            hex(&last)
        )
        .unwrap();
        self.case_no += 1;
    }

    fn run_put(&mut self, f: HqIdctPutFunc, stride: usize, bp: i32, pf: i32) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 64];
        let mut dst = [0u8; DST_SIZE];
        make_block64(&mut blk, bp, 0x1234_5678 ^ c);
        prep_dst(&mut dst, stride, pf, 0x9ABC_DEF0 ^ c);
        f(&mut dst[DST_OFF..], stride as isize, &mut blk);
        let bb = i16_le_bytes(&blk);
        let label = format!("c={c} s={stride} bp={bp} pf={pf}");
        let b0 = hex(&dst[..8]);
        let last = hex(&dst[DST_SIZE - 8..]);
        writeln!(
            self.out,
            "put {label} fnv={:016x} bfnv={:016x} b0={b0} last={last}",
            fnv1a(&dst),
            fnv1a(&bb)
        )
        .unwrap();
        self.case_no += 1;
    }

    fn run_ctx_init(&mut self) {
        let mut ctx = HQDSPContext {
            idct_put: hq_idct_put,
        };
        ff_hqdsp_init(&mut ctx);
        let expected: HqIdctPutFunc = hq_idct_put;
        // Address comparison (see the unit test); cast to usize to sidestep
        // clippy::fn_ptr_comparisons.
        let ptr = usize::from((ctx.idct_put as usize) == (expected as usize));
        writeln!(self.out, "ctx_init c={} ptr={}", self.case_no, ptr).unwrap();
        self.case_no += 1;
    }
}

/// Case battery, in the exact order of the C harness's `main`.
fn run_all_cases(t: &mut Transcript) {
    // row battery
    for bp in 0..24 {
        t.run_row(bp);
    }
    t.run_row_sweep();
    for &v in &EDGE12 {
        t.run_row_dc(v);
    }
    // col battery
    for bp in 0..24 {
        t.run_col(bp);
    }
    t.run_col_sweep();
    for &v in &EDGE12 {
        t.run_col_dc(v);
    }
    // put battery: full pattern sweep on 5 strides
    for &s in &STRIDES5 {
        for bp in 0..136 {
            t.run_put(hq_idct_put, s, bp, 0);
        }
    }
    // put battery: key patterns on all 14 strides
    for &s in &STRIDES14 {
        for &bp in &[0i32, 1, 2, 3, 4, 133, 134, 135] {
            t.run_put(hq_idct_put, s, bp, 0);
        }
    }
    // put battery: pixel fills on all 14 strides
    for &s in &STRIDES14 {
        for pf in 0..5 {
            t.run_put(hq_idct_put, s, 133, pf);
        }
    }
    // put battery: pattern x fill at stride 16
    for &bp in &[0i32, 1, 2, 3, 4, 133, 134, 135] {
        for pf in 0..5 {
            t.run_put(hq_idct_put, 16, bp, pf);
        }
    }
    // put battery: hash sweep
    for i in 0..120u32 {
        let h1 = hash32(i * 6 + 1);
        let h2 = hash32(i * 6 + 2);
        let h3 = hash32(i * 6 + 3);
        t.run_put(
            hq_idct_put,
            STRIDES14[(h1 % 14) as usize],
            (h2 % 136) as i32,
            (h3 % 5) as i32,
        );
    }
    // context dispatch
    t.run_ctx_init();
    let mut ctx = HQDSPContext {
        idct_put: hq_idct_put,
    };
    ff_hqdsp_init(&mut ctx);
    t.run_put(ctx.idct_put, 16, 133, 0);
    t.run_put(ctx.idct_put, 9, 1, 2);
    t.run_put(ctx.idct_put, 17, 2, 3);
    t.run_put(ctx.idct_put, 5, 135, 4);
    t.run_put(ctx.idct_put, 33, 0, 0);
    t.run_put(ctx.idct_put, 64, 4, 1);
}

/// The 1103-line digest transcript produced by the C harness.
const ORACLE_TRANSCRIPT: &str = r#"row c=0 bp=0 fnv=a31e272015f12c43 b0=0000000000000000 last=0000000000000000
row c=1 bp=1 fnv=a31e272015f12c43 b0=0000000000000000 last=0000000000000000
row c=2 bp=2 fnv=f4f95cf985ae5993 b0=f8ff0600faff0400 last=fcff0200feff0000
row c=3 bp=3 fnv=c40288fdc39b1c82 b0=00000200feff0400 last=fcff0600faff0800
row c=4 bp=4 fnv=d0500a526ae60d92 b0=00c0a01b6064cce7 last=3498a8d058af00c0
row c=5 bp=5 fnv=66c70e7a6a52a163 b0=3075307530753075 last=3075307530753075
row c=6 bp=6 fnv=9c472e8551a6431b b0=3075586360425417 last=ace8a0bda89cd08a
row c=7 bp=7 fnv=fd773c1fefcad533 b0=3075883078cfd08a last=d08a78cf88303075
row c=8 bp=8 fnv=9cef880bf3209d3b b0=307584e4c075b4b1 last=4c4e408a7c1bd08a
row c=9 bp=9 fnv=5f22c99bac7f5fb3 b0=3075d08ad08a3075 last=3075d08ad08a3075
row c=10 bp=10 fnv=394ea3d7bb22d993 b0=30752031242964af last=9c50dcd6e0ced08a
row c=11 bp=11 fnv=43e0c21297f148f3 b0=307514e5ec1ad08a last=d08aec1a14e53075
row c=12 bp=12 fnv=1fa96f385bc964cb b0=307544b274f3d8b2 last=284d8c0cbc4dd08a
row c=13 bp=13 fnv=02886fb99f583943 b0=d08ad08ad08ad08a last=d08ad08ad08ad08a
row c=14 bp=14 fnv=9366a895cad9195b b0=d08aa49ca0bdace8 last=541760425c633075
row c=15 bp=15 fnv=3a570205f0e279d3 b0=d08a74cf8c303075 last=30758c3074cfd08a
row c=16 bp=16 fnv=312e89a80d1aa85b b0=d08a801b388a504e last=b0b1c87580e43075
row c=17 bp=17 fnv=3f5b5a90ec3f2113 b0=d08a30753075d08a last=d08a30753075d08a
row c=18 bp=18 fnv=c2f3ab91e294e003 b0=d08ae4ced4d6a050 last=60af2c291c313075
row c=19 bp=19 fnv=18efa5b027923d03 b0=d08ae81a18e53075 last=307518e5e81ad08a
row c=20 bp=20 fnv=7e1bb1bf94edbca3 b0=d08ab84d8c0c284d last=d8b274f348b23075
row c=21 bp=21 fnv=d8fe0ea6a14aac70 b0=245680a0845aa816 last=5087dc6950e4f4e9
row c=22 bp=22 fnv=711d8ae6eff1ad65 b0=ecbd6a7396ef702a last=a87b86b8ea082482
row c=23 bp=23 fnv=4d7239134a72afa3 b0=fcff0400fcff0400 last=fcff0400fcff0400
row_sweep c=24 fnv=c5f1fd466ef28b83 b0=0000000000000000 last=ffffffffffffffff
row_dc c=25 dc=0 fnv=a31e272015f12c43 b0=0000000000000000 last=0000000000000000
row_dc c=26 dc=1 fnv=969786ac90dba7a3 b0=0100010001000100 last=0100010001000100
row_dc c=27 dc=-1 fnv=c4e8abfa4543d433 b0=ffffffffffffffff last=ffffffffffffffff
row_dc c=28 dc=255 fnv=f421638254b4dee3 b0=ff00ff00ff00ff00 last=ff00ff00ff00ff00
row_dc c=29 dc=256 fnv=b28e2872cca95363 b0=0001000100010001 last=0001000100010001
row_dc c=30 dc=257 fnv=f9dbd55202e74853 b0=0101010101010101 last=0101010101010101
row_dc c=31 dc=32767 fnv=a31a0433cc1b3533 b0=ff7fff7fff7fff7f last=ff7fff7fff7fff7f
row_dc c=32 dc=-32768 fnv=f0c872e6d70cf643 b0=0080008000800080 last=0080008000800080
row_dc c=33 dc=12345 fnv=45e1eb0ad9466763 b0=3930393039303930 last=3930393039303930
row_dc c=34 dc=-12345 fnv=69a5120f15117ed3 b0=c7cfc7cfc7cfc7cf last=c7cfc7cfc7cfc7cf
row_dc c=35 dc=16384 fnv=7260526ff3e80ec3 b0=0040004000400040 last=0040004000400040
row_dc c=36 dc=-16384 fnv=c00b9e36b5058bc3 b0=00c000c000c000c0 last=00c000c000c000c0
col c=37 bp=0 fnv=fc671dc216928983 b0=8000000000000000 last=0000000000000000
col c=38 bp=1 fnv=c87cdbc385d42c84 b0=c0f8000000000000 last=0000000000000000
col c=39 bp=2 fnv=7dbfbdffe479782a b0=4008000000000000 last=0000000000000000
col c=40 bp=3 fnv=fc671dc216928983 b0=8000000000000000 last=0000000000000000
col c=41 bp=4 fnv=39252bfbef53fdc1 b0=58fb000000000000 last=0000000000000000
col c=42 bp=5 fnv=6004cb2a2d319c73 b0=6a01000000000000 last=0000000000000000
col c=43 bp=6 fnv=e3d4415c5dfcb36e b0=5502000000000000 last=0000000000000000
col c=44 bp=7 fnv=d38295cf4031ff03 b0=6a01000000000000 last=0000000000000000
col c=45 bp=8 fnv=ee187905b1e9117c b0=6a01000000000000 last=0000000000000000
col c=46 bp=9 fnv=06d0bdb2b5bb6993 b0=6a01000000000000 last=0000000000000000
col c=47 bp=10 fnv=80ec0546c110c3c1 b0=6a01000000000000 last=0000000000000000
col c=48 bp=11 fnv=3a606dd392dc4413 b0=f500000000000000 last=0000000000000000
col c=49 bp=12 fnv=d470fe284baf7117 b0=bb00000000000000 last=0000000000000000
col c=50 bp=13 fnv=f27375e1daabd273 b0=96ff000000000000 last=0000000000000000
col c=51 bp=14 fnv=c965675a3dd75b52 b0=abfe000000000000 last=0000000000000000
col c=52 bp=15 fnv=08eee6231dca3a33 b0=96ff000000000000 last=0000000000000000
col c=53 bp=16 fnv=502e903094430c31 b0=96ff000000000000 last=0000000000000000
col c=54 bp=17 fnv=3a6737efaba51b63 b0=96ff000000000000 last=0000000000000000
col c=55 bp=18 fnv=a4eba6534a6b4509 b0=96ff000000000000 last=0000000000000000
col c=56 bp=19 fnv=edec6c743181fb03 b0=0b00000000000000 last=0000000000000000
col c=57 bp=20 fnv=9d8296ef5a86dbb7 b0=4500000000000000 last=0000000000000000
col c=58 bp=21 fnv=f6026defb391872f b0=90fd000000000000 last=0000000000000000
col c=59 bp=22 fnv=3ebd643bb3f9a9a4 b0=abfe000000000000 last=0000000000000000
col c=60 bp=23 fnv=681f14116d00ba74 b0=4001000000000000 last=0000000000000000
col_sweep c=61 fnv=7087c4a43e7e8383 b0=8000000000000000 last=0000000000000000
col_dc c=62 dc=0 fnv=fc671dc216928983 b0=8000000000000000 last=0000000000000000
col_dc c=63 dc=1 fnv=fc671dc216928983 b0=8000000000000000 last=0000000000000000
col_dc c=64 dc=-1 fnv=fc671dc216928983 b0=8000000000000000 last=0000000000000000
col_dc c=65 dc=255 fnv=f3b948b4a0084783 b0=8200000000000000 last=0000000000000000
col_dc c=66 dc=256 fnv=f3b948b4a0084783 b0=8200000000000000 last=0000000000000000
col_dc c=67 dc=257 fnv=f3b948b4a0084783 b0=8200000000000000 last=0000000000000000
col_dc c=68 dc=32767 fnv=82ec379de460ee83 b0=8001000000000000 last=0000000000000000
col_dc c=69 dc=-32768 fnv=5629acfb18546883 b0=80ff000000000000 last=0000000000000000
col_dc c=70 dc=12345 fnv=4487d7952e196b83 b0=e000000000000000 last=0000000000000000
col_dc c=71 dc=-12345 fnv=eca826df439fa983 b0=2000000000000000 last=0000000000000000
col_dc c=72 dc=16384 fnv=782d316cb4e0ee83 b0=0001000000000000 last=0000000000000000
col_dc c=73 dc=-16384 fnv=306c537b2ff38983 b0=0000000000000000 last=0000000000000000
put c=74 s=8 bp=0 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=75 s=8 bp=1 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=76 s=8 bp=2 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=77 s=8 bp=3 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=78 s=8 bp=4 pf=0 fnv=20cf4ce794c0fa71 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=79 s=8 bp=5 pf=0 fnv=b533f9595ca54b93 bfnv=4bf6d9c726781803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=80 s=8 bp=6 pf=0 fnv=ee716767fed15333 bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=81 s=8 bp=7 pf=0 fnv=34d41bd6cdb0bcc3 bfnv=06f22b5a2e599103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=82 s=8 bp=8 pf=0 fnv=a92873bcc89c9253 bfnv=b397cf590fa762f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=83 s=8 bp=9 pf=0 fnv=854ad867e20206b3 bfnv=57b5a78b67b22a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=84 s=8 bp=10 pf=0 fnv=fe8b4c7fd7d52833 bfnv=8912ea8793700e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=85 s=8 bp=11 pf=0 fnv=985ab5aed0e051e3 bfnv=cffc075fd9985883 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=86 s=8 bp=12 pf=0 fnv=ddbf157eb268f153 bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=87 s=8 bp=13 pf=0 fnv=c91c3ba836fdc0bb bfnv=243cd109430f1d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=88 s=8 bp=14 pf=0 fnv=3d17c838eefc8ccd bfnv=1559095acad7af7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=89 s=8 bp=15 pf=0 fnv=de21e48782165b9b bfnv=536613aabe365213 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=90 s=8 bp=16 pf=0 fnv=f557a3dfcaecacc1 bfnv=f2732eea33776786 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=91 s=8 bp=17 pf=0 fnv=ef764dd29fa202d3 bfnv=c9d987326aef7953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=92 s=8 bp=18 pf=0 fnv=22e15af6357782ef bfnv=5a4a9b2f362ccc6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=93 s=8 bp=19 pf=0 fnv=ef3b94aae819cecb bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=94 s=8 bp=20 pf=0 fnv=bfe1448b6cba38a9 bfnv=450045afcac4c363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=95 s=8 bp=21 pf=0 fnv=e83a28404479e7c3 bfnv=2fa31788fe299103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=96 s=8 bp=22 pf=0 fnv=ff58b41b7fb275c3 bfnv=38fb878564c1e943 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=97 s=8 bp=23 pf=0 fnv=9934c1dcd298d433 bfnv=7336f03c2bdb8b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=98 s=8 bp=24 pf=0 fnv=d797628b47d4c373 bfnv=b386046283a7cdc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=99 s=8 bp=25 pf=0 fnv=1fa636fc9d8fb3d3 bfnv=bbe4bcf76f2e8fa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=100 s=8 bp=26 pf=0 fnv=af2b237140b8c0cb bfnv=7074df93aa64e76b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=101 s=8 bp=27 pf=0 fnv=ac93a0779062eb83 bfnv=22b15218d0e3c933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=102 s=8 bp=28 pf=0 fnv=60f2cb60f8c6a493 bfnv=b1ffe80785a17f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=103 s=8 bp=29 pf=0 fnv=23e4d3ea108e66db bfnv=1f5a9f5f6e2e7bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=104 s=8 bp=30 pf=0 fnv=ecfb822a490ab6cb bfnv=489971e5b721a4e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=105 s=8 bp=31 pf=0 fnv=090f3fd7615ec837 bfnv=f289ebbdb659ba27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=106 s=8 bp=32 pf=0 fnv=89147201705bf26f bfnv=f54c97d459be8e5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=107 s=8 bp=33 pf=0 fnv=bf15577cc149ec93 bfnv=0f0f96ca5ff2dbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=108 s=8 bp=34 pf=0 fnv=3c62ce0367c7ba0d bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=109 s=8 bp=35 pf=0 fnv=717e149460e6a861 bfnv=b317faee4101bd97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=110 s=8 bp=36 pf=0 fnv=3ea4aeae8b037821 bfnv=9d5499ac2d51f2a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=111 s=8 bp=37 pf=0 fnv=4f83774869dc6db3 bfnv=cc0ad531dbb38a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=112 s=8 bp=38 pf=0 fnv=77336ff7adcc72b3 bfnv=085d2380dd607e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=113 s=8 bp=39 pf=0 fnv=54a186529526f853 bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=114 s=8 bp=40 pf=0 fnv=6177c46a5e993573 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=115 s=8 bp=41 pf=0 fnv=9a96b05778e9d0d3 bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=116 s=8 bp=42 pf=0 fnv=4b25ae173ae53593 bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=117 s=8 bp=43 pf=0 fnv=6165a0aa808e9253 bfnv=5223dca6a96cff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=118 s=8 bp=44 pf=0 fnv=423e650aca3acc73 bfnv=41aab8130be1a8a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=119 s=8 bp=45 pf=0 fnv=9ca67e9946fc37db bfnv=bffe83d6f978e363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=120 s=8 bp=46 pf=0 fnv=10a8ad1a8777aac1 bfnv=ad4097f5f19de2eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=121 s=8 bp=47 pf=0 fnv=9596f1b785a13163 bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=122 s=8 bp=48 pf=0 fnv=01b45b20ef0e2efd bfnv=a16bbe345f29471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=123 s=8 bp=49 pf=0 fnv=16a7c90fa82d8693 bfnv=e3a4804fe8c63d73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=124 s=8 bp=50 pf=0 fnv=26f2fd4e94c5e5a4 bfnv=8da6902cb2f30fb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=125 s=8 bp=51 pf=0 fnv=c44357b886f4412b bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=126 s=8 bp=52 pf=0 fnv=d6c908a58c83b894 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=127 s=8 bp=53 pf=0 fnv=bc4106c1b648bec3 bfnv=cc51626ea99dbd43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=128 s=8 bp=54 pf=0 fnv=0c8f09f4b4d4a953 bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=129 s=8 bp=55 pf=0 fnv=6b2a39bb893a3ef3 bfnv=7647376b0077cae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=130 s=8 bp=56 pf=0 fnv=7da7ed123447890b bfnv=135328d6167788e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=131 s=8 bp=57 pf=0 fnv=b5d7cf0a5028ca53 bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=132 s=8 bp=58 pf=0 fnv=7f5f341ecc5a0df3 bfnv=c59c9470deaef0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=133 s=8 bp=59 pf=0 fnv=3814064678e8ce83 bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=134 s=8 bp=60 pf=0 fnv=e6df1a8e31643a7b bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=135 s=8 bp=61 pf=0 fnv=5883b2c7fde0883b bfnv=09f94cc3b63e6243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=136 s=8 bp=62 pf=0 fnv=f6901e729e7da75a bfnv=06151fa1d116bba0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=137 s=8 bp=63 pf=0 fnv=49801de528183173 bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=138 s=8 bp=64 pf=0 fnv=3915319a47d34f2b bfnv=7d2412384a5c1723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=139 s=8 bp=65 pf=0 fnv=98ad9a20d8780f93 bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=140 s=8 bp=66 pf=0 fnv=b35a7604d5e32e77 bfnv=e23e547cd5bc17a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=141 s=8 bp=67 pf=0 fnv=0e21b794ee3363d3 bfnv=8db374ce09d88323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=142 s=8 bp=68 pf=0 fnv=4ba0513b923f8c1e bfnv=a5365498e0eaaa38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=143 s=8 bp=69 pf=0 fnv=56185b314ccba5d3 bfnv=420abc8e559eb803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=144 s=8 bp=70 pf=0 fnv=e65dbd110e2cb5b3 bfnv=9e44456087a4a283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=145 s=8 bp=71 pf=0 fnv=794a1aef7c17bb63 bfnv=e6f73f79ae4b5f83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=146 s=8 bp=72 pf=0 fnv=57bfcbd50a6d17d3 bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=147 s=8 bp=73 pf=0 fnv=1e864e9bb24bfcf3 bfnv=1ca4585e90087283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=148 s=8 bp=74 pf=0 fnv=f3a679847b537f33 bfnv=078e4ee56c4e3223 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=149 s=8 bp=75 pf=0 fnv=9326c96ede2f72c3 bfnv=1ac10039d35af643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=150 s=8 bp=76 pf=0 fnv=66070966f4620e53 bfnv=4da488288ef38e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=151 s=8 bp=77 pf=0 fnv=0bf7b792d6a8c5bb bfnv=5a19055fede0efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=152 s=8 bp=78 pf=0 fnv=75b28d5fe3546129 bfnv=3a75e771548134bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=153 s=8 bp=79 pf=0 fnv=3b15f1e410bfc19b bfnv=f6b259a749d85cd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=154 s=8 bp=80 pf=0 fnv=a02437cab4901b25 bfnv=43dbd535f784357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=155 s=8 bp=81 pf=0 fnv=4c3ef6fb9805cbd3 bfnv=50133b2ceccbec53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=156 s=8 bp=82 pf=0 fnv=ff547098afc583b7 bfnv=5b088b73ae18c097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=157 s=8 bp=83 pf=0 fnv=99afa306b2e96dbb bfnv=75e205af6f79662b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=158 s=8 bp=84 pf=0 fnv=75d506bfb7605e35 bfnv=02a078131ba0752b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=159 s=8 bp=85 pf=0 fnv=aa8eb5caa04efbc3 bfnv=a61a793d800ed603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=160 s=8 bp=86 pf=0 fnv=41b98d896d4488d3 bfnv=b6bd52a2d09bb8c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=161 s=8 bp=87 pf=0 fnv=fcbd60ff38b20673 bfnv=c1be55d904d4b3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=162 s=8 bp=88 pf=0 fnv=f1ef518a4ae3ff13 bfnv=4f087f15f53108cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=163 s=8 bp=89 pf=0 fnv=68bb6927a10933d3 bfnv=548ff0d5f6cb15a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=164 s=8 bp=90 pf=0 fnv=b3e0a519caa9e9ab bfnv=f07f9c6ce578ec6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=165 s=8 bp=91 pf=0 fnv=442cb11f604bd543 bfnv=313007f67426db33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=166 s=8 bp=92 pf=0 fnv=3b6dc3b7519128d3 bfnv=5d99fc75be7e7e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=167 s=8 bp=93 pf=0 fnv=4e3e274b15a4a9db bfnv=16da9e99d3b17f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=168 s=8 bp=94 pf=0 fnv=a52343fab34d2a03 bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=169 s=8 bp=95 pf=0 fnv=7327ba6cb5806dd7 bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=170 s=8 bp=96 pf=0 fnv=9b59ee135e30666f bfnv=806afdfc5ec728d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=171 s=8 bp=97 pf=0 fnv=d808bbe778c89393 bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=172 s=8 bp=98 pf=0 fnv=33625fdffd60d3b1 bfnv=7ada2e7d7db3285e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=173 s=8 bp=99 pf=0 fnv=e8f667fa5829b2d5 bfnv=45e35cb590840367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=174 s=8 bp=100 pf=0 fnv=121e06472a6be6d8 bfnv=503678ec3fc3d9f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=175 s=8 bp=101 pf=0 fnv=06132c3c392a17b3 bfnv=005e7310e7afe283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=176 s=8 bp=102 pf=0 fnv=acec5ca33fff6033 bfnv=4d82e66e452cad43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=177 s=8 bp=103 pf=0 fnv=0328c4d98315dc53 bfnv=52e00049469529c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=178 s=8 bp=104 pf=0 fnv=31a5c026bb3955d3 bfnv=1e251f4a3fcd8f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=179 s=8 bp=105 pf=0 fnv=df1b8b089a9650d3 bfnv=ee54a5499e752ec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=180 s=8 bp=106 pf=0 fnv=2c7845378e731393 bfnv=bff2a0701d5b3b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=181 s=8 bp=107 pf=0 fnv=a924c9862bf0f953 bfnv=8a05173584888ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=182 s=8 bp=108 pf=0 fnv=6f4366e0d04c2c93 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=183 s=8 bp=109 pf=0 fnv=f9ad31f31f04c95b bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=184 s=8 bp=110 pf=0 fnv=e03a5d8354ccc045 bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=185 s=8 bp=111 pf=0 fnv=b7f003df6d2e6223 bfnv=34cf6fa2159279b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=186 s=8 bp=112 pf=0 fnv=ebb55712be0accf9 bfnv=4878638cfe2987fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=187 s=8 bp=113 pf=0 fnv=bd80e30fcd928493 bfnv=e339de28883b4cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=188 s=8 bp=114 pf=0 fnv=59182fdf659358f3 bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=189 s=8 bp=115 pf=0 fnv=6f8edb04a0ca069b bfnv=67a28e10a51d5f7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=190 s=8 bp=116 pf=0 fnv=53b31f91eb8b73ca bfnv=ce40848dbd1e9df6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=191 s=8 bp=117 pf=0 fnv=b5865229c3959ac3 bfnv=d5352eaecd3c2c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=192 s=8 bp=118 pf=0 fnv=772e7702046d4d73 bfnv=8167a5ecb4a318a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=193 s=8 bp=119 pf=0 fnv=c01c0be7537d2d73 bfnv=dcc2eb5a85b317e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=194 s=8 bp=120 pf=0 fnv=3b2cfff32b4c3bb3 bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=195 s=8 bp=121 pf=0 fnv=18ad737cf902cc53 bfnv=7278f308ade58a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=196 s=8 bp=122 pf=0 fnv=292f1276fc75fb53 bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=197 s=8 bp=123 pf=0 fnv=7300b507f23c3f83 bfnv=8145297fa65083e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=198 s=8 bp=124 pf=0 fnv=bea328a2337c23ab bfnv=85ab8d7e25929323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=199 s=8 bp=125 pf=0 fnv=4bd40300885805bb bfnv=aa51e079f642e343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=200 s=8 bp=126 pf=0 fnv=6c351c072cd9ff98 bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=201 s=8 bp=127 pf=0 fnv=0f76830df17b9c43 bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=202 s=8 bp=128 pf=0 fnv=232028e394ef96b6 bfnv=63d29a311284b1f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=203 s=8 bp=129 pf=0 fnv=b20dba25ba0a4393 bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=204 s=8 bp=130 pf=0 fnv=284d8f8578ae8e5e bfnv=4fa9f2268d693aa0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=205 s=8 bp=131 pf=0 fnv=46a1ea0e871a6853 bfnv=6447426bdd41a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=206 s=8 bp=132 pf=0 fnv=d842f943d305ed64 bfnv=d58c3f06aea5aa0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=207 s=8 bp=133 pf=0 fnv=50125c176e843586 bfnv=98213cc37bf50c52 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=208 s=8 bp=134 pf=0 fnv=e0181ced34f8faa5 bfnv=3105f0d3794a7f9f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=209 s=8 bp=135 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=210 s=16 bp=0 pf=0 fnv=64185df73cba704e bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=211 s=16 bp=1 pf=0 fnv=37af3374b657ce74 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=212 s=16 bp=2 pf=0 fnv=607af5f375f2ee55 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=213 s=16 bp=3 pf=0 fnv=0d2d206dfb656df9 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=214 s=16 bp=4 pf=0 fnv=c5300f37e5ff33d6 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=215 s=16 bp=5 pf=0 fnv=357deac90ca97eec bfnv=4bf6d9c726781803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=216 s=16 bp=6 pf=0 fnv=ccbf216c7b3adeaf bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=217 s=16 bp=7 pf=0 fnv=4824720b10e4dd66 bfnv=06f22b5a2e599103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=218 s=16 bp=8 pf=0 fnv=f0247ab4b44eacff bfnv=b397cf590fa762f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=219 s=16 bp=9 pf=0 fnv=3d66f86ddf685019 bfnv=57b5a78b67b22a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=220 s=16 bp=10 pf=0 fnv=4eadb2b78c041910 bfnv=8912ea8793700e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=221 s=16 bp=11 pf=0 fnv=6b50ae23beb1c721 bfnv=cffc075fd9985883 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=222 s=16 bp=12 pf=0 fnv=37a26bfb937fcc67 bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=223 s=16 bp=13 pf=0 fnv=7db264b049abbf5a bfnv=243cd109430f1d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=224 s=16 bp=14 pf=0 fnv=428f50e057562d36 bfnv=1559095acad7af7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=225 s=16 bp=15 pf=0 fnv=421343d27ed76eab bfnv=536613aabe365213 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=226 s=16 bp=16 pf=0 fnv=34404635f6ecb0df bfnv=f2732eea33776786 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=227 s=16 bp=17 pf=0 fnv=5f5b8475e09649f4 bfnv=c9d987326aef7953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=228 s=16 bp=18 pf=0 fnv=c54903e9af054bc8 bfnv=5a4a9b2f362ccc6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=229 s=16 bp=19 pf=0 fnv=6565a58855cca25a bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=230 s=16 bp=20 pf=0 fnv=2fea6b27042bee33 bfnv=450045afcac4c363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=231 s=16 bp=21 pf=0 fnv=3eda296efa4d4b9d bfnv=2fa31788fe299103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=232 s=16 bp=22 pf=0 fnv=dcec35614097fb6e bfnv=38fb878564c1e943 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=233 s=16 bp=23 pf=0 fnv=b3cb7aa5c25f1f86 bfnv=7336f03c2bdb8b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=234 s=16 bp=24 pf=0 fnv=820d31578df4f377 bfnv=b386046283a7cdc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=235 s=16 bp=25 pf=0 fnv=d6ec43b1cd8d67c7 bfnv=bbe4bcf76f2e8fa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=236 s=16 bp=26 pf=0 fnv=0ffae8984db941b7 bfnv=7074df93aa64e76b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=237 s=16 bp=27 pf=0 fnv=90215c2dfb5dab14 bfnv=22b15218d0e3c933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=238 s=16 bp=28 pf=0 fnv=bc4b8b1e10080e22 bfnv=b1ffe80785a17f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=239 s=16 bp=29 pf=0 fnv=8cb836a5e63ad1c5 bfnv=1f5a9f5f6e2e7bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=240 s=16 bp=30 pf=0 fnv=fff9a84914567e1f bfnv=489971e5b721a4e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=241 s=16 bp=31 pf=0 fnv=cd2cdd3da2007d1b bfnv=f289ebbdb659ba27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=242 s=16 bp=32 pf=0 fnv=5d4633670063474f bfnv=f54c97d459be8e5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=243 s=16 bp=33 pf=0 fnv=91d5fa064e8da9e9 bfnv=0f0f96ca5ff2dbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=244 s=16 bp=34 pf=0 fnv=216aa9e126dae202 bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=245 s=16 bp=35 pf=0 fnv=ce565b06bf6ae1c7 bfnv=b317faee4101bd97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=246 s=16 bp=36 pf=0 fnv=b472c4c20fddd782 bfnv=9d5499ac2d51f2a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=247 s=16 bp=37 pf=0 fnv=a52bf77841c91b2d bfnv=cc0ad531dbb38a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=248 s=16 bp=38 pf=0 fnv=9f2b8b06d22c107f bfnv=085d2380dd607e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=249 s=16 bp=39 pf=0 fnv=da254ac92696901e bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=250 s=16 bp=40 pf=0 fnv=c035ddfd11e561a8 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=251 s=16 bp=41 pf=0 fnv=a679dcea973eef2a bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=252 s=16 bp=42 pf=0 fnv=a3956e4c852babb2 bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=253 s=16 bp=43 pf=0 fnv=c032728829ccb94b bfnv=5223dca6a96cff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=254 s=16 bp=44 pf=0 fnv=3dfc0630ca39f9b3 bfnv=41aab8130be1a8a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=255 s=16 bp=45 pf=0 fnv=11c88e220da972ea bfnv=bffe83d6f978e363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=256 s=16 bp=46 pf=0 fnv=7b2bd2458d07c696 bfnv=ad4097f5f19de2eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=257 s=16 bp=47 pf=0 fnv=b19cc8b87988b728 bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=258 s=16 bp=48 pf=0 fnv=d2e6e4732a8de972 bfnv=a16bbe345f29471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=259 s=16 bp=49 pf=0 fnv=85fa861a51c4ebef bfnv=e3a4804fe8c63d73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=260 s=16 bp=50 pf=0 fnv=cd08a612e039e81d bfnv=8da6902cb2f30fb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=261 s=16 bp=51 pf=0 fnv=5fcf603b80be5388 bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=262 s=16 bp=52 pf=0 fnv=8453903f7a4f33e2 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=263 s=16 bp=53 pf=0 fnv=82257f46300f0c0e bfnv=cc51626ea99dbd43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=264 s=16 bp=54 pf=0 fnv=df0985be85b66f09 bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=265 s=16 bp=55 pf=0 fnv=c65f63ccf4fc7256 bfnv=7647376b0077cae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=266 s=16 bp=56 pf=0 fnv=043e5e49850efeae bfnv=135328d6167788e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=267 s=16 bp=57 pf=0 fnv=1cea0e90bf9ca223 bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=268 s=16 bp=58 pf=0 fnv=174ae1c600589b48 bfnv=c59c9470deaef0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=269 s=16 bp=59 pf=0 fnv=f7ca1aaccc4983f6 bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=270 s=16 bp=60 pf=0 fnv=0d0ea12bdf0a5235 bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=271 s=16 bp=61 pf=0 fnv=335793e0e57d372b bfnv=09f94cc3b63e6243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=272 s=16 bp=62 pf=0 fnv=386a9128fbcd33dc bfnv=06151fa1d116bba0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=273 s=16 bp=63 pf=0 fnv=b13c2d1719509861 bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=274 s=16 bp=64 pf=0 fnv=3ef2aa5673296e3a bfnv=7d2412384a5c1723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=275 s=16 bp=65 pf=0 fnv=65c66b6af5773a4f bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=276 s=16 bp=66 pf=0 fnv=f1c98723b19babaf bfnv=e23e547cd5bc17a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=277 s=16 bp=67 pf=0 fnv=daaed52d88b039ed bfnv=8db374ce09d88323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=278 s=16 bp=68 pf=0 fnv=58302b1c34b4fc8d bfnv=a5365498e0eaaa38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=279 s=16 bp=69 pf=0 fnv=11436bd514659e60 bfnv=420abc8e559eb803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=280 s=16 bp=70 pf=0 fnv=02116bf56e22ae70 bfnv=9e44456087a4a283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=281 s=16 bp=71 pf=0 fnv=965c33ef076102b8 bfnv=e6f73f79ae4b5f83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=282 s=16 bp=72 pf=0 fnv=5fba6c3d1d50bfc2 bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=283 s=16 bp=73 pf=0 fnv=939759d7779b623c bfnv=1ca4585e90087283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=284 s=16 bp=74 pf=0 fnv=516a26302d41f927 bfnv=078e4ee56c4e3223 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=285 s=16 bp=75 pf=0 fnv=84eeb99cd7a0b6df bfnv=1ac10039d35af643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=286 s=16 bp=76 pf=0 fnv=07fc95593f921c83 bfnv=4da488288ef38e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=287 s=16 bp=77 pf=0 fnv=2b5241db750a70f1 bfnv=5a19055fede0efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=288 s=16 bp=78 pf=0 fnv=1e650b743e7c4abf bfnv=3a75e771548134bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=289 s=16 bp=79 pf=0 fnv=1276b2f0faa2c016 bfnv=f6b259a749d85cd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=290 s=16 bp=80 pf=0 fnv=868efb77c7799437 bfnv=43dbd535f784357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=291 s=16 bp=81 pf=0 fnv=3f529c8f45e9aad0 bfnv=50133b2ceccbec53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=292 s=16 bp=82 pf=0 fnv=a44d54d7da5017d6 bfnv=5b088b73ae18c097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=293 s=16 bp=83 pf=0 fnv=9882862b8700c5f3 bfnv=75e205af6f79662b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=294 s=16 bp=84 pf=0 fnv=607aab466c4daef4 bfnv=02a078131ba0752b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=295 s=16 bp=85 pf=0 fnv=b53fc5efaa405e30 bfnv=a61a793d800ed603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=296 s=16 bp=86 pf=0 fnv=51470ee608c9279e bfnv=b6bd52a2d09bb8c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=297 s=16 bp=87 pf=0 fnv=8c234db8e5161cb5 bfnv=c1be55d904d4b3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=298 s=16 bp=88 pf=0 fnv=3a5b4d352fbca7eb bfnv=4f087f15f53108cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=299 s=16 bp=89 pf=0 fnv=1bcb9c2ab51a67df bfnv=548ff0d5f6cb15a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=300 s=16 bp=90 pf=0 fnv=88b36687a7dd4ae6 bfnv=f07f9c6ce578ec6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=301 s=16 bp=91 pf=0 fnv=98781047e8288240 bfnv=313007f67426db33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=302 s=16 bp=92 pf=0 fnv=2445adfe1e799f12 bfnv=5d99fc75be7e7e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=303 s=16 bp=93 pf=0 fnv=bd30f4fa6a776626 bfnv=16da9e99d3b17f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=304 s=16 bp=94 pf=0 fnv=b2bd0450f8e47ba1 bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=305 s=16 bp=95 pf=0 fnv=e966e2b75ce81b7d bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=306 s=16 bp=96 pf=0 fnv=b28d30a00cdbe5c3 bfnv=806afdfc5ec728d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=307 s=16 bp=97 pf=0 fnv=2bdbb8744c5e9cdd bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=308 s=16 bp=98 pf=0 fnv=f6e4f65d7c5264a5 bfnv=7ada2e7d7db3285e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=309 s=16 bp=99 pf=0 fnv=15061530489cddbc bfnv=45e35cb590840367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=310 s=16 bp=100 pf=0 fnv=6d7a884a580d3b35 bfnv=503678ec3fc3d9f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=311 s=16 bp=101 pf=0 fnv=b25fa9dcba9d88ff bfnv=005e7310e7afe283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=312 s=16 bp=102 pf=0 fnv=c380f0b63513ec6f bfnv=4d82e66e452cad43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=313 s=16 bp=103 pf=0 fnv=787d645ff816e8c8 bfnv=52e00049469529c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=314 s=16 bp=104 pf=0 fnv=ebc972fc0e6f3cb8 bfnv=1e251f4a3fcd8f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=315 s=16 bp=105 pf=0 fnv=32ef07ee781f3451 bfnv=ee54a5499e752ec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=316 s=16 bp=106 pf=0 fnv=73f3c7fce4d76264 bfnv=bff2a0701d5b3b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=317 s=16 bp=107 pf=0 fnv=ff7a344e7f87a8f3 bfnv=8a05173584888ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=318 s=16 bp=108 pf=0 fnv=a8634417baf40e04 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=319 s=16 bp=109 pf=0 fnv=57783ed38f5419bc bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=320 s=16 bp=110 pf=0 fnv=61ea9e423ee0f9b9 bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=321 s=16 bp=111 pf=0 fnv=dce288ef323bf48e bfnv=34cf6fa2159279b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=322 s=16 bp=112 pf=0 fnv=d3b780d38712b155 bfnv=4878638cfe2987fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=323 s=16 bp=113 pf=0 fnv=9932cb09030584e1 bfnv=e339de28883b4cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=324 s=16 bp=114 pf=0 fnv=d4ef940672b78efc bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=325 s=16 bp=115 pf=0 fnv=517cac25ee223e02 bfnv=67a28e10a51d5f7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=326 s=16 bp=116 pf=0 fnv=5344a25689e32a81 bfnv=ce40848dbd1e9df6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=327 s=16 bp=117 pf=0 fnv=e4045e490c014891 bfnv=d5352eaecd3c2c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=328 s=16 bp=118 pf=0 fnv=5ef2efc29d897093 bfnv=8167a5ecb4a318a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=329 s=16 bp=119 pf=0 fnv=78148a40cf6099f6 bfnv=dcc2eb5a85b317e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=330 s=16 bp=120 pf=0 fnv=4121a4a459771a4f bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=331 s=16 bp=121 pf=0 fnv=89d9838a36713970 bfnv=7278f308ade58a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=332 s=16 bp=122 pf=0 fnv=01f0268a29ca7961 bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=333 s=16 bp=123 pf=0 fnv=3fb9df64f875cbae bfnv=8145297fa65083e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=334 s=16 bp=124 pf=0 fnv=4125c3fad8ecadc0 bfnv=85ab8d7e25929323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=335 s=16 bp=125 pf=0 fnv=73af70c5b86d74ff bfnv=aa51e079f642e343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=336 s=16 bp=126 pf=0 fnv=b5c225d31b2cb859 bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=337 s=16 bp=127 pf=0 fnv=17d5332e8c92beb5 bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=338 s=16 bp=128 pf=0 fnv=022c6e75135fcfbd bfnv=63d29a311284b1f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=339 s=16 bp=129 pf=0 fnv=346c3bc331a50392 bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=340 s=16 bp=130 pf=0 fnv=ded926725996c372 bfnv=4fa9f2268d693aa0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=341 s=16 bp=131 pf=0 fnv=ca3539cb50b2c2c9 bfnv=6447426bdd41a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=342 s=16 bp=132 pf=0 fnv=520b084aace5968b bfnv=d58c3f06aea5aa0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=343 s=16 bp=133 pf=0 fnv=d9f6a4d0d3dbbacd bfnv=c3b064f29ecab9b0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=344 s=16 bp=134 pf=0 fnv=c627ba6775e3590a bfnv=52a36dd5c7e32127 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=345 s=16 bp=135 pf=0 fnv=2c1b1e370e635c92 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=346 s=17 bp=0 pf=0 fnv=ab542e3e37458f92 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=347 s=17 bp=1 pf=0 fnv=b3d9c1733a5fca47 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=348 s=17 bp=2 pf=0 fnv=8731ed92ed8994b4 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=349 s=17 bp=3 pf=0 fnv=9a3129f702bd8004 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=350 s=17 bp=4 pf=0 fnv=3f10fce70b38a2f5 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=351 s=17 bp=5 pf=0 fnv=253f64117d699a8c bfnv=4bf6d9c726781803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=352 s=17 bp=6 pf=0 fnv=859047a7361f0e9f bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=353 s=17 bp=7 pf=0 fnv=ae2a8b88e6df7bbc bfnv=06f22b5a2e599103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=354 s=17 bp=8 pf=0 fnv=be8d42f345590a31 bfnv=b397cf590fa762f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=355 s=17 bp=9 pf=0 fnv=2cdee80ef04ef25a bfnv=57b5a78b67b22a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=356 s=17 bp=10 pf=0 fnv=fa80a30536d48287 bfnv=8912ea8793700e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=357 s=17 bp=11 pf=0 fnv=019027ab62fd63c5 bfnv=cffc075fd9985883 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=358 s=17 bp=12 pf=0 fnv=cae8746a0991dafe bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=359 s=17 bp=13 pf=0 fnv=ca4c3a5265f2d399 bfnv=243cd109430f1d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=360 s=17 bp=14 pf=0 fnv=03456078fb3e891a bfnv=1559095acad7af7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=361 s=17 bp=15 pf=0 fnv=edd1b78fb5deb343 bfnv=536613aabe365213 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=362 s=17 bp=16 pf=0 fnv=4668e3bd4c40e933 bfnv=f2732eea33776786 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=363 s=17 bp=17 pf=0 fnv=ac149b82823241c7 bfnv=c9d987326aef7953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=364 s=17 bp=18 pf=0 fnv=eaa5e5f700ecc9a0 bfnv=5a4a9b2f362ccc6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=365 s=17 bp=19 pf=0 fnv=77750a432fb5d497 bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=366 s=17 bp=20 pf=0 fnv=7eec153f12e7e427 bfnv=450045afcac4c363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=367 s=17 bp=21 pf=0 fnv=18ec8c2560102fb1 bfnv=2fa31788fe299103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=368 s=17 bp=22 pf=0 fnv=9fb6da62655d885c bfnv=38fb878564c1e943 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=369 s=17 bp=23 pf=0 fnv=ed7be2f4d12e350d bfnv=7336f03c2bdb8b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=370 s=17 bp=24 pf=0 fnv=a582322f8afd8b3d bfnv=b386046283a7cdc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=371 s=17 bp=25 pf=0 fnv=52fbf6be369971ac bfnv=bbe4bcf76f2e8fa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=372 s=17 bp=26 pf=0 fnv=2bd9da1c5cc15285 bfnv=7074df93aa64e76b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=373 s=17 bp=27 pf=0 fnv=c8f9f5da532996f6 bfnv=22b15218d0e3c933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=374 s=17 bp=28 pf=0 fnv=437f3732492d287c bfnv=b1ffe80785a17f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=375 s=17 bp=29 pf=0 fnv=0bfdaee1a8f26d88 bfnv=1f5a9f5f6e2e7bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=376 s=17 bp=30 pf=0 fnv=a38f51e3bf6edb77 bfnv=489971e5b721a4e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=377 s=17 bp=31 pf=0 fnv=c0b85c854fa37311 bfnv=f289ebbdb659ba27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=378 s=17 bp=32 pf=0 fnv=9e76bdb6fcb58f8b bfnv=f54c97d459be8e5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=379 s=17 bp=33 pf=0 fnv=625801cdfb7d3636 bfnv=0f0f96ca5ff2dbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=380 s=17 bp=34 pf=0 fnv=575736c65fbfc420 bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=381 s=17 bp=35 pf=0 fnv=57ecc9b8e73e699d bfnv=b317faee4101bd97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=382 s=17 bp=36 pf=0 fnv=ab9a525b0d534796 bfnv=9d5499ac2d51f2a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=383 s=17 bp=37 pf=0 fnv=4dab6c0650e3cb7f bfnv=cc0ad531dbb38a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=384 s=17 bp=38 pf=0 fnv=a6092bbefd8f02bb bfnv=085d2380dd607e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=385 s=17 bp=39 pf=0 fnv=3cd685f8d8f5e81d bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=386 s=17 bp=40 pf=0 fnv=4c063673b0851687 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=387 s=17 bp=41 pf=0 fnv=26becd612b2731e1 bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=388 s=17 bp=42 pf=0 fnv=34db9f4d8db365dc bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=389 s=17 bp=43 pf=0 fnv=fcc948aaeb905075 bfnv=5223dca6a96cff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=390 s=17 bp=44 pf=0 fnv=665684610722c205 bfnv=41aab8130be1a8a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=391 s=17 bp=45 pf=0 fnv=a2f70dfd46b77fdf bfnv=bffe83d6f978e363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=392 s=17 bp=46 pf=0 fnv=7cd179f0bd1ec533 bfnv=ad4097f5f19de2eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=393 s=17 bp=47 pf=0 fnv=824917741b4e6127 bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=394 s=17 bp=48 pf=0 fnv=239e12bb005224dc bfnv=a16bbe345f29471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=395 s=17 bp=49 pf=0 fnv=09cfe0a719656cf7 bfnv=e3a4804fe8c63d73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=396 s=17 bp=50 pf=0 fnv=cdcd26988814c79e bfnv=8da6902cb2f30fb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=397 s=17 bp=51 pf=0 fnv=05a825016e6b620e bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=398 s=17 bp=52 pf=0 fnv=0b166c7f5aa2c163 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=399 s=17 bp=53 pf=0 fnv=c7bd27ddf76b6ac8 bfnv=cc51626ea99dbd43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=400 s=17 bp=54 pf=0 fnv=c0f7130610c63b7c bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=401 s=17 bp=55 pf=0 fnv=b4b4029d195a5ac9 bfnv=7647376b0077cae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=402 s=17 bp=56 pf=0 fnv=4249a5562cb6357b bfnv=135328d6167788e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=403 s=17 bp=57 pf=0 fnv=e300f22da53c63ad bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=404 s=17 bp=58 pf=0 fnv=cf7cc44eee55a4da bfnv=c59c9470deaef0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=405 s=17 bp=59 pf=0 fnv=0523e1e9a79d15e3 bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=406 s=17 bp=60 pf=0 fnv=ad451a3da123d39a bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=407 s=17 bp=61 pf=0 fnv=c625a210dad25d55 bfnv=09f94cc3b63e6243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=408 s=17 bp=62 pf=0 fnv=8751c3bd7210e647 bfnv=06151fa1d116bba0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=409 s=17 bp=63 pf=0 fnv=c04fdd7860e0ab94 bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=410 s=17 bp=64 pf=0 fnv=54aafe095be27109 bfnv=7d2412384a5c1723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=411 s=17 bp=65 pf=0 fnv=50e253d6d752efac bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=412 s=17 bp=66 pf=0 fnv=20e805cca7b47fee bfnv=e23e547cd5bc17a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=413 s=17 bp=67 pf=0 fnv=d067035000c92621 bfnv=8db374ce09d88323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=414 s=17 bp=68 pf=0 fnv=e47e74f337729513 bfnv=a5365498e0eaaa38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=415 s=17 bp=69 pf=0 fnv=600ba78946023aac bfnv=420abc8e559eb803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=416 s=17 bp=70 pf=0 fnv=07529a270faafbb3 bfnv=9e44456087a4a283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=417 s=17 bp=71 pf=0 fnv=bc05082e6acfa523 bfnv=e6f73f79ae4b5f83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=418 s=17 bp=72 pf=0 fnv=7a75203744826c1f bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=419 s=17 bp=73 pf=0 fnv=574807129f51ab9a bfnv=1ca4585e90087283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=420 s=17 bp=74 pf=0 fnv=8bd298ea16b5c914 bfnv=078e4ee56c4e3223 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=421 s=17 bp=75 pf=0 fnv=81be18a69255f191 bfnv=1ac10039d35af643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=422 s=17 bp=76 pf=0 fnv=e1753ea47d4704b7 bfnv=4da488288ef38e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=423 s=17 bp=77 pf=0 fnv=cf096310c33b306c bfnv=5a19055fede0efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=424 s=17 bp=78 pf=0 fnv=25a7ea29bab05250 bfnv=3a75e771548134bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=425 s=17 bp=79 pf=0 fnv=a65b5a03d1fd1b42 bfnv=f6b259a749d85cd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=426 s=17 bp=80 pf=0 fnv=7b64b267075221ce bfnv=43dbd535f784357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=427 s=17 bp=81 pf=0 fnv=1b243348926a55d0 bfnv=50133b2ceccbec53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=428 s=17 bp=82 pf=0 fnv=fb76f103b2d3716f bfnv=5b088b73ae18c097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=429 s=17 bp=83 pf=0 fnv=04bf851eebd05f63 bfnv=75e205af6f79662b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=430 s=17 bp=84 pf=0 fnv=8dda5b00308c2ffd bfnv=02a078131ba0752b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=431 s=17 bp=85 pf=0 fnv=c82539b33af75c85 bfnv=a61a793d800ed603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=432 s=17 bp=86 pf=0 fnv=0efc39e477a6680b bfnv=b6bd52a2d09bb8c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=433 s=17 bp=87 pf=0 fnv=9b6957156fbb8a8f bfnv=c1be55d904d4b3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=434 s=17 bp=88 pf=0 fnv=01e14dcc8f752cc8 bfnv=4f087f15f53108cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=435 s=17 bp=89 pf=0 fnv=de3cddebe803a7a3 bfnv=548ff0d5f6cb15a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=436 s=17 bp=90 pf=0 fnv=3354d298739a90fd bfnv=f07f9c6ce578ec6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=437 s=17 bp=91 pf=0 fnv=38fc0f7993797c53 bfnv=313007f67426db33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=438 s=17 bp=92 pf=0 fnv=84681eb34719cd67 bfnv=5d99fc75be7e7e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=439 s=17 bp=93 pf=0 fnv=41c720365b0adaf3 bfnv=16da9e99d3b17f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=440 s=17 bp=94 pf=0 fnv=2dc2bd3684fb4ec2 bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=441 s=17 bp=95 pf=0 fnv=35937cfe30738d32 bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=442 s=17 bp=96 pf=0 fnv=057ab2b3ca48fae5 bfnv=806afdfc5ec728d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=443 s=17 bp=97 pf=0 fnv=091f05cf91f87990 bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=444 s=17 bp=98 pf=0 fnv=72dba031feaad8ee bfnv=7ada2e7d7db3285e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=445 s=17 bp=99 pf=0 fnv=f90cac977fd806bf bfnv=45e35cb590840367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=446 s=17 bp=100 pf=0 fnv=c383f9f0efa458cf bfnv=503678ec3fc3d9f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=447 s=17 bp=101 pf=0 fnv=09e22d3363463731 bfnv=005e7310e7afe283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=448 s=17 bp=102 pf=0 fnv=3f3047960ec721de bfnv=4d82e66e452cad43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=449 s=17 bp=103 pf=0 fnv=154910a00ee0391c bfnv=52e00049469529c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=450 s=17 bp=104 pf=0 fnv=44e8a0c7c5354489 bfnv=1e251f4a3fcd8f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=451 s=17 bp=105 pf=0 fnv=57292cc2cc6d7c23 bfnv=ee54a5499e752ec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=452 s=17 bp=106 pf=0 fnv=2da3cf17f50edea3 bfnv=bff2a0701d5b3b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=453 s=17 bp=107 pf=0 fnv=6740855f3eaf7457 bfnv=8a05173584888ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=454 s=17 bp=108 pf=0 fnv=3f4b92a3cd0da16a bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=455 s=17 bp=109 pf=0 fnv=64def071e6d7cd37 bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=456 s=17 bp=110 pf=0 fnv=99c35fa4a97abd07 bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=457 s=17 bp=111 pf=0 fnv=73dacca73ae0ccda bfnv=34cf6fa2159279b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=458 s=17 bp=112 pf=0 fnv=68a998c0237384bf bfnv=4878638cfe2987fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=459 s=17 bp=113 pf=0 fnv=e4d2459ba1f813ca bfnv=e339de28883b4cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=460 s=17 bp=114 pf=0 fnv=a4e577c0cee36357 bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=461 s=17 bp=115 pf=0 fnv=3e382634b5edea2e bfnv=67a28e10a51d5f7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=462 s=17 bp=116 pf=0 fnv=4cd78b3bc06a7202 bfnv=ce40848dbd1e9df6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=463 s=17 bp=117 pf=0 fnv=1038122b400a5fd4 bfnv=d5352eaecd3c2c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=464 s=17 bp=118 pf=0 fnv=5596c5d01675f3e1 bfnv=8167a5ecb4a318a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=465 s=17 bp=119 pf=0 fnv=999fd983eb0083a6 bfnv=dcc2eb5a85b317e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=466 s=17 bp=120 pf=0 fnv=c95becce0f4419c9 bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=467 s=17 bp=121 pf=0 fnv=7679409785214bac bfnv=7278f308ade58a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=468 s=17 bp=122 pf=0 fnv=9cf22d78f607a344 bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=469 s=17 bp=123 pf=0 fnv=fcb73118dc7a1245 bfnv=8145297fa65083e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=470 s=17 bp=124 pf=0 fnv=be71608f5c4468bc bfnv=85ab8d7e25929323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=471 s=17 bp=125 pf=0 fnv=697a81940cdb8432 bfnv=aa51e079f642e343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=472 s=17 bp=126 pf=0 fnv=9d73f8ab65abbc02 bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=473 s=17 bp=127 pf=0 fnv=4bec782f29aeaac3 bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=474 s=17 bp=128 pf=0 fnv=71c07a20f7bb79e2 bfnv=63d29a311284b1f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=475 s=17 bp=129 pf=0 fnv=8bc1f5ab2c80d1c6 bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=476 s=17 bp=130 pf=0 fnv=d042df94ac962cd9 bfnv=4fa9f2268d693aa0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=477 s=17 bp=131 pf=0 fnv=3fc995c06b49111a bfnv=6447426bdd41a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=478 s=17 bp=132 pf=0 fnv=fc0ec026dbeea3d6 bfnv=d58c3f06aea5aa0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=479 s=17 bp=133 pf=0 fnv=732475f2a16c682a bfnv=5ca3c98173f0c1d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=480 s=17 bp=134 pf=0 fnv=38d81bbf28a392a6 bfnv=883d09cc6ff71f70 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=481 s=17 bp=135 pf=0 fnv=64812abf06704736 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=482 s=33 bp=0 pf=0 fnv=a7ecefd3840e4599 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=483 s=33 bp=1 pf=0 fnv=db3cf7a70bf210ff bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=484 s=33 bp=2 pf=0 fnv=dc6907dd821fbbad bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=485 s=33 bp=3 pf=0 fnv=6b9dfd1a38371de3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=486 s=33 bp=4 pf=0 fnv=a8bce1293dfa8969 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=487 s=33 bp=5 pf=0 fnv=72d8cbb4c42e46a6 bfnv=4bf6d9c726781803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=488 s=33 bp=6 pf=0 fnv=6bc09cd8bf4af4ef bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=489 s=33 bp=7 pf=0 fnv=fa42caa27320b5a2 bfnv=06f22b5a2e599103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=490 s=33 bp=8 pf=0 fnv=af782bab48c5b404 bfnv=b397cf590fa762f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=491 s=33 bp=9 pf=0 fnv=43f9816215809f97 bfnv=57b5a78b67b22a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=492 s=33 bp=10 pf=0 fnv=82d43feb496eb065 bfnv=8912ea8793700e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=493 s=33 bp=11 pf=0 fnv=15d1295b82bd502c bfnv=cffc075fd9985883 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=494 s=33 bp=12 pf=0 fnv=104b96228519d45e bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=495 s=33 bp=13 pf=0 fnv=258b55bc2a97f8c0 bfnv=243cd109430f1d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=496 s=33 bp=14 pf=0 fnv=9c83856a693e17ca bfnv=1559095acad7af7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=497 s=33 bp=15 pf=0 fnv=a96e761c10549e07 bfnv=536613aabe365213 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=498 s=33 bp=16 pf=0 fnv=a7370112ebb98edf bfnv=f2732eea33776786 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=499 s=33 bp=17 pf=0 fnv=9a3d792f3473a03d bfnv=c9d987326aef7953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=500 s=33 bp=18 pf=0 fnv=e799c2a31d9118de bfnv=5a4a9b2f362ccc6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=501 s=33 bp=19 pf=0 fnv=b3a24f80ca5915f8 bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=502 s=33 bp=20 pf=0 fnv=21369010b48f7e3b bfnv=450045afcac4c363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=503 s=33 bp=21 pf=0 fnv=dac989ad6e7f4015 bfnv=2fa31788fe299103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=504 s=33 bp=22 pf=0 fnv=a5905d0cdeec3955 bfnv=38fb878564c1e943 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=505 s=33 bp=23 pf=0 fnv=f11a225695651fbf bfnv=7336f03c2bdb8b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=506 s=33 bp=24 pf=0 fnv=82e56ece7158ac09 bfnv=b386046283a7cdc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=507 s=33 bp=25 pf=0 fnv=a5fea63ccd47b010 bfnv=bbe4bcf76f2e8fa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=508 s=33 bp=26 pf=0 fnv=c20ca9592bc3c0aa bfnv=7074df93aa64e76b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=509 s=33 bp=27 pf=0 fnv=eac4642641489055 bfnv=22b15218d0e3c933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=510 s=33 bp=28 pf=0 fnv=58bb24b4b941e13a bfnv=b1ffe80785a17f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=511 s=33 bp=29 pf=0 fnv=a42abf5bd4c4e442 bfnv=1f5a9f5f6e2e7bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=512 s=33 bp=30 pf=0 fnv=cc92810eb7df8ead bfnv=489971e5b721a4e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=513 s=33 bp=31 pf=0 fnv=249bc0295886beec bfnv=f289ebbdb659ba27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=514 s=33 bp=32 pf=0 fnv=6a29952ea3d154a9 bfnv=f54c97d459be8e5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=515 s=33 bp=33 pf=0 fnv=8cdcd14768d05cd8 bfnv=0f0f96ca5ff2dbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=516 s=33 bp=34 pf=0 fnv=e6f9d8a3df40919f bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=517 s=33 bp=35 pf=0 fnv=223ab36b3d81c428 bfnv=b317faee4101bd97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=518 s=33 bp=36 pf=0 fnv=8664ddd3cd060353 bfnv=9d5499ac2d51f2a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=519 s=33 bp=37 pf=0 fnv=20372944841ecbc4 bfnv=cc0ad531dbb38a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=520 s=33 bp=38 pf=0 fnv=9a630dc9efdf762d bfnv=085d2380dd607e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=521 s=33 bp=39 pf=0 fnv=adb421f1bad60698 bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=522 s=33 bp=40 pf=0 fnv=34a2e0e9273c05f0 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=523 s=33 bp=41 pf=0 fnv=1f6402ac1b0a938e bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=524 s=33 bp=42 pf=0 fnv=81f10927fe367bb0 bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=525 s=33 bp=43 pf=0 fnv=56fd86b924049540 bfnv=5223dca6a96cff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=526 s=33 bp=44 pf=0 fnv=57b51cf5771b21df bfnv=41aab8130be1a8a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=527 s=33 bp=45 pf=0 fnv=bb3f99ddc59992e7 bfnv=bffe83d6f978e363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=528 s=33 bp=46 pf=0 fnv=af300a78a3ee5f1c bfnv=ad4097f5f19de2eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=529 s=33 bp=47 pf=0 fnv=009d7489ef9b1f9d bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=530 s=33 bp=48 pf=0 fnv=16cbe60a5f1699b1 bfnv=a16bbe345f29471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=531 s=33 bp=49 pf=0 fnv=d20fb532c1c23d7f bfnv=e3a4804fe8c63d73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=532 s=33 bp=50 pf=0 fnv=608d4c820f035069 bfnv=8da6902cb2f30fb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=533 s=33 bp=51 pf=0 fnv=d85bf7dd29e15105 bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=534 s=33 bp=52 pf=0 fnv=2576c83a4e30ab2f bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=535 s=33 bp=53 pf=0 fnv=403152aec3f0ef07 bfnv=cc51626ea99dbd43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=536 s=33 bp=54 pf=0 fnv=bc3f3f5e678dc755 bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=537 s=33 bp=55 pf=0 fnv=fbeb73ba5a3ade1a bfnv=7647376b0077cae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=538 s=33 bp=56 pf=0 fnv=69a0c8011e1ff92a bfnv=135328d6167788e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=539 s=33 bp=57 pf=0 fnv=73b3d63d273f4b33 bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=540 s=33 bp=58 pf=0 fnv=3de9341468de23c4 bfnv=c59c9470deaef0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=541 s=33 bp=59 pf=0 fnv=adfec7edb19f674f bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=542 s=33 bp=60 pf=0 fnv=320b0fe0c732fc2f bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=543 s=33 bp=61 pf=0 fnv=7dcdf76793041597 bfnv=09f94cc3b63e6243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=544 s=33 bp=62 pf=0 fnv=3214181c39418c5f bfnv=06151fa1d116bba0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=545 s=33 bp=63 pf=0 fnv=0a2d1d9498570f04 bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=546 s=33 bp=64 pf=0 fnv=73a0cb088f6ef4b6 bfnv=7d2412384a5c1723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=547 s=33 bp=65 pf=0 fnv=d299a2c8763e686e bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=548 s=33 bp=66 pf=0 fnv=6c877e3d4ff7a24a bfnv=e23e547cd5bc17a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=549 s=33 bp=67 pf=0 fnv=992deb554127cd03 bfnv=8db374ce09d88323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=550 s=33 bp=68 pf=0 fnv=146b03d2b26bf94a bfnv=a5365498e0eaaa38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=551 s=33 bp=69 pf=0 fnv=bd1466bc005c30c9 bfnv=420abc8e559eb803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=552 s=33 bp=70 pf=0 fnv=9fe536416db7793a bfnv=9e44456087a4a283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=553 s=33 bp=71 pf=0 fnv=e263ab1f58af878e bfnv=e6f73f79ae4b5f83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=554 s=33 bp=72 pf=0 fnv=05501366426eb9ce bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=555 s=33 bp=73 pf=0 fnv=604bb7f82af1ffb8 bfnv=1ca4585e90087283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=556 s=33 bp=74 pf=0 fnv=3b04177f5c3ca801 bfnv=078e4ee56c4e3223 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=557 s=33 bp=75 pf=0 fnv=1ecfcacb0b690c50 bfnv=1ac10039d35af643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=558 s=33 bp=76 pf=0 fnv=28ec92dbb39aa968 bfnv=4da488288ef38e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=559 s=33 bp=77 pf=0 fnv=9ed78c6f7d6afe3c bfnv=5a19055fede0efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=560 s=33 bp=78 pf=0 fnv=d93636371c68d4e7 bfnv=3a75e771548134bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=561 s=33 bp=79 pf=0 fnv=fa1bfca0a9358d81 bfnv=f6b259a749d85cd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=562 s=33 bp=80 pf=0 fnv=357cc91f10fdd674 bfnv=43dbd535f784357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=563 s=33 bp=81 pf=0 fnv=0d6260c5696009ef bfnv=50133b2ceccbec53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=564 s=33 bp=82 pf=0 fnv=e7c14d8583f18740 bfnv=5b088b73ae18c097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=565 s=33 bp=83 pf=0 fnv=b1fdc0445a252a65 bfnv=75e205af6f79662b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=566 s=33 bp=84 pf=0 fnv=47315a1b79bc92f0 bfnv=02a078131ba0752b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=567 s=33 bp=85 pf=0 fnv=d629ced998ea473f bfnv=a61a793d800ed603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=568 s=33 bp=86 pf=0 fnv=7d57739487662faf bfnv=b6bd52a2d09bb8c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=569 s=33 bp=87 pf=0 fnv=bf02ff92777ed3ae bfnv=c1be55d904d4b3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=570 s=33 bp=88 pf=0 fnv=a00cac7f7a695587 bfnv=4f087f15f53108cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=571 s=33 bp=89 pf=0 fnv=a0f49a67ea5ce9a7 bfnv=548ff0d5f6cb15a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=572 s=33 bp=90 pf=0 fnv=97f8e7d6140cc29d bfnv=f07f9c6ce578ec6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=573 s=33 bp=91 pf=0 fnv=a668eaa85e3cd0e9 bfnv=313007f67426db33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=574 s=33 bp=92 pf=0 fnv=b0509e63c0c2f516 bfnv=5d99fc75be7e7e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=575 s=33 bp=93 pf=0 fnv=5c1828e3c0a86274 bfnv=16da9e99d3b17f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=576 s=33 bp=94 pf=0 fnv=9b8ad9101574c5c6 bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=577 s=33 bp=95 pf=0 fnv=e3477a10e69557ba bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=578 s=33 bp=96 pf=0 fnv=9ae6f96a05ab7b40 bfnv=806afdfc5ec728d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=579 s=33 bp=97 pf=0 fnv=d226b50ac603952d bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=580 s=33 bp=98 pf=0 fnv=ce397433a1db015e bfnv=7ada2e7d7db3285e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=581 s=33 bp=99 pf=0 fnv=032a0eaadabbe963 bfnv=45e35cb590840367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=582 s=33 bp=100 pf=0 fnv=c6c78e9c0a61e656 bfnv=503678ec3fc3d9f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=583 s=33 bp=101 pf=0 fnv=bb581d9c3d2e7478 bfnv=005e7310e7afe283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=584 s=33 bp=102 pf=0 fnv=15ad5356c0ddd634 bfnv=4d82e66e452cad43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=585 s=33 bp=103 pf=0 fnv=30cec5b62e7e8070 bfnv=52e00049469529c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=586 s=33 bp=104 pf=0 fnv=9c6e4da3c2fadb4e bfnv=1e251f4a3fcd8f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=587 s=33 bp=105 pf=0 fnv=fdc30609339a65b2 bfnv=ee54a5499e752ec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=588 s=33 bp=106 pf=0 fnv=31bb43b493c0e80b bfnv=bff2a0701d5b3b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=589 s=33 bp=107 pf=0 fnv=b66f45f6a5a40b1a bfnv=8a05173584888ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=590 s=33 bp=108 pf=0 fnv=56ed13023c525919 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=591 s=33 bp=109 pf=0 fnv=45a3d9b341c6ea9f bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=592 s=33 bp=110 pf=0 fnv=7e2cccbe757651af bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=593 s=33 bp=111 pf=0 fnv=be62339497acdb3c bfnv=34cf6fa2159279b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=594 s=33 bp=112 pf=0 fnv=3f99e92156af838e bfnv=4878638cfe2987fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=595 s=33 bp=113 pf=0 fnv=1eab40eb24472af2 bfnv=e339de28883b4cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=596 s=33 bp=114 pf=0 fnv=ca3a26d4b7b6567a bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=597 s=33 bp=115 pf=0 fnv=cb2389f3a4b8aeba bfnv=67a28e10a51d5f7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=598 s=33 bp=116 pf=0 fnv=479fec517b4980a8 bfnv=ce40848dbd1e9df6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=599 s=33 bp=117 pf=0 fnv=fb7f034ea7a12a90 bfnv=d5352eaecd3c2c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=600 s=33 bp=118 pf=0 fnv=ae424070bedf3c50 bfnv=8167a5ecb4a318a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=601 s=33 bp=119 pf=0 fnv=de8ea011d5279eb1 bfnv=dcc2eb5a85b317e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=602 s=33 bp=120 pf=0 fnv=a5c2a1a29a842ada bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=603 s=33 bp=121 pf=0 fnv=1e658a19a3a7f371 bfnv=7278f308ade58a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=604 s=33 bp=122 pf=0 fnv=93c53498f765492c bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=605 s=33 bp=123 pf=0 fnv=0c70524fad961767 bfnv=8145297fa65083e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=606 s=33 bp=124 pf=0 fnv=9015f62ea23dcdaf bfnv=85ab8d7e25929323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=607 s=33 bp=125 pf=0 fnv=7bf7e5f526cb4526 bfnv=aa51e079f642e343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=608 s=33 bp=126 pf=0 fnv=2c341ed5ea8f67ea bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=609 s=33 bp=127 pf=0 fnv=740e514d61f50258 bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=610 s=33 bp=128 pf=0 fnv=03466cef09243aaa bfnv=63d29a311284b1f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=611 s=33 bp=129 pf=0 fnv=cabd46f3cd21a71c bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=612 s=33 bp=130 pf=0 fnv=863a1f9adbef83ff bfnv=4fa9f2268d693aa0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=613 s=33 bp=131 pf=0 fnv=ae927a7c389746ac bfnv=6447426bdd41a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=614 s=33 bp=132 pf=0 fnv=82dce9b69be77d34 bfnv=d58c3f06aea5aa0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=615 s=33 bp=133 pf=0 fnv=7a451bc1c1f6a283 bfnv=c86175a466877ee6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=616 s=33 bp=134 pf=0 fnv=f02ee3fc35758c13 bfnv=588b52978b53720f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=617 s=33 bp=135 pf=0 fnv=6469d46599605da5 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=618 s=64 bp=0 pf=0 fnv=b68be967eb95cc93 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=619 s=64 bp=1 pf=0 fnv=c20612f0373a514f bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=620 s=64 bp=2 pf=0 fnv=9b6b1ac538be34e7 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=621 s=64 bp=3 pf=0 fnv=befc87a3d592d579 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=622 s=64 bp=4 pf=0 fnv=d22b59e144aa03bf bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=623 s=64 bp=5 pf=0 fnv=b3819bc846447d2c bfnv=4bf6d9c726781803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=624 s=64 bp=6 pf=0 fnv=34a5beb539ed5a51 bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=625 s=64 bp=7 pf=0 fnv=30f04296ce2ce18b bfnv=06f22b5a2e599103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=626 s=64 bp=8 pf=0 fnv=2b14f3b6c1544ec2 bfnv=b397cf590fa762f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=627 s=64 bp=9 pf=0 fnv=ba2cd1a1ecb83cb1 bfnv=57b5a78b67b22a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=628 s=64 bp=10 pf=0 fnv=770f05e659a7756b bfnv=8912ea8793700e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=629 s=64 bp=11 pf=0 fnv=cb3faf3d05e63919 bfnv=cffc075fd9985883 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=630 s=64 bp=12 pf=0 fnv=fa93bb9648905bac bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=631 s=64 bp=13 pf=0 fnv=2b72ebfa0c4c3640 bfnv=243cd109430f1d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=632 s=64 bp=14 pf=0 fnv=9b379d200049774d bfnv=1559095acad7af7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=633 s=64 bp=15 pf=0 fnv=f478ddb7b4097997 bfnv=536613aabe365213 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=634 s=64 bp=16 pf=0 fnv=2d54b2641f9354ef bfnv=f2732eea33776786 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=635 s=64 bp=17 pf=0 fnv=f0706dcbb940e441 bfnv=c9d987326aef7953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=636 s=64 bp=18 pf=0 fnv=5e5b94dcb9497fbe bfnv=5a4a9b2f362ccc6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=637 s=64 bp=19 pf=0 fnv=36209d6aec55f469 bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=638 s=64 bp=20 pf=0 fnv=4495aa112d1920de bfnv=450045afcac4c363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=639 s=64 bp=21 pf=0 fnv=032c4e5e44fe5d6e bfnv=2fa31788fe299103 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=640 s=64 bp=22 pf=0 fnv=815ae2f0f019118d bfnv=38fb878564c1e943 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=641 s=64 bp=23 pf=0 fnv=5bdf3f6ad00be3c5 bfnv=7336f03c2bdb8b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=642 s=64 bp=24 pf=0 fnv=9d8e0046301e81e1 bfnv=b386046283a7cdc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=643 s=64 bp=25 pf=0 fnv=78681a298e458b45 bfnv=bbe4bcf76f2e8fa3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=644 s=64 bp=26 pf=0 fnv=29afb8b8a93fc4e4 bfnv=7074df93aa64e76b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=645 s=64 bp=27 pf=0 fnv=42150fe82b33a818 bfnv=22b15218d0e3c933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=646 s=64 bp=28 pf=0 fnv=ed060dbe38ef666d bfnv=b1ffe80785a17f93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=647 s=64 bp=29 pf=0 fnv=5535421d432b3085 bfnv=1f5a9f5f6e2e7bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=648 s=64 bp=30 pf=0 fnv=956cd2e1d7e3ea1c bfnv=489971e5b721a4e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=649 s=64 bp=31 pf=0 fnv=1944daa635ec760d bfnv=f289ebbdb659ba27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=650 s=64 bp=32 pf=0 fnv=e019bbcb9562b8c9 bfnv=f54c97d459be8e5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=651 s=64 bp=33 pf=0 fnv=89891ec0f6caba87 bfnv=0f0f96ca5ff2dbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=652 s=64 bp=34 pf=0 fnv=a3f55d6de2087d1d bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=653 s=64 bp=35 pf=0 fnv=4c44682dfc443066 bfnv=b317faee4101bd97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=654 s=64 bp=36 pf=0 fnv=c7cc0d1a66e590ce bfnv=9d5499ac2d51f2a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=655 s=64 bp=37 pf=0 fnv=1d9f93c9d67c4e7d bfnv=cc0ad531dbb38a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=656 s=64 bp=38 pf=0 fnv=e96dd2748f105036 bfnv=085d2380dd607e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=657 s=64 bp=39 pf=0 fnv=a026dee373c92d09 bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=658 s=64 bp=40 pf=0 fnv=3e3798682d6f61c7 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=659 s=64 bp=41 pf=0 fnv=75b9d88ce407cfdf bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=660 s=64 bp=42 pf=0 fnv=0337390dcac625a4 bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=661 s=64 bp=43 pf=0 fnv=067bc42889173470 bfnv=5223dca6a96cff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=662 s=64 bp=44 pf=0 fnv=cac0c6ebce440c8c bfnv=41aab8130be1a8a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=663 s=64 bp=45 pf=0 fnv=e938132119aee6b9 bfnv=bffe83d6f978e363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=664 s=64 bp=46 pf=0 fnv=b52f9dd256040d0d bfnv=ad4097f5f19de2eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=665 s=64 bp=47 pf=0 fnv=890cf2f6bf8fcb1f bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=666 s=64 bp=48 pf=0 fnv=a3a6eea267d4ad61 bfnv=a16bbe345f29471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=667 s=64 bp=49 pf=0 fnv=2b9c87829b990ddc bfnv=e3a4804fe8c63d73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=668 s=64 bp=50 pf=0 fnv=90d1a70201f87532 bfnv=8da6902cb2f30fb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=669 s=64 bp=51 pf=0 fnv=9a257f7fe144bb47 bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=670 s=64 bp=52 pf=0 fnv=c7c082aa79f583a9 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=671 s=64 bp=53 pf=0 fnv=e9d63e988bf2a3bf bfnv=cc51626ea99dbd43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=672 s=64 bp=54 pf=0 fnv=ecb0b28b77c13579 bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=673 s=64 bp=55 pf=0 fnv=9a85c3ebda6e23bc bfnv=7647376b0077cae3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=674 s=64 bp=56 pf=0 fnv=4c4c8144823f400b bfnv=135328d6167788e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=675 s=64 bp=57 pf=0 fnv=bb037663aaa1ea3f bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=676 s=64 bp=58 pf=0 fnv=416f1313043a86c1 bfnv=c59c9470deaef0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=677 s=64 bp=59 pf=0 fnv=c9454fbfc520726b bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=678 s=64 bp=60 pf=0 fnv=d4adabc475c7315c bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=679 s=64 bp=61 pf=0 fnv=d876bd21e5043a26 bfnv=09f94cc3b63e6243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=680 s=64 bp=62 pf=0 fnv=745159b5083a26b0 bfnv=06151fa1d116bba0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=681 s=64 bp=63 pf=0 fnv=af05d53b9f5be86a bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=682 s=64 bp=64 pf=0 fnv=01e798c20269f85c bfnv=7d2412384a5c1723 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=683 s=64 bp=65 pf=0 fnv=ed3c7c2896f5034b bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=684 s=64 bp=66 pf=0 fnv=6aadbe917f9c70db bfnv=e23e547cd5bc17a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=685 s=64 bp=67 pf=0 fnv=f213ae36e6382cfd bfnv=8db374ce09d88323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=686 s=64 bp=68 pf=0 fnv=d5ad515a7811de41 bfnv=a5365498e0eaaa38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=687 s=64 bp=69 pf=0 fnv=36a4fc7503075501 bfnv=420abc8e559eb803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=688 s=64 bp=70 pf=0 fnv=49c13fe52021b6a8 bfnv=9e44456087a4a283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=689 s=64 bp=71 pf=0 fnv=b785f58e46d6bf00 bfnv=e6f73f79ae4b5f83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=690 s=64 bp=72 pf=0 fnv=c7600fc40378a431 bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=691 s=64 bp=73 pf=0 fnv=48808aebf6b4ae23 bfnv=1ca4585e90087283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=692 s=64 bp=74 pf=0 fnv=42d6cfaed013f6d2 bfnv=078e4ee56c4e3223 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=693 s=64 bp=75 pf=0 fnv=67628925a24658b9 bfnv=1ac10039d35af643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=694 s=64 bp=76 pf=0 fnv=3290b7bfc6c087de bfnv=4da488288ef38e43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=695 s=64 bp=77 pf=0 fnv=0835edbf972e3a16 bfnv=5a19055fede0efc3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=696 s=64 bp=78 pf=0 fnv=9667f44b3ab30cf8 bfnv=3a75e771548134bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=697 s=64 bp=79 pf=0 fnv=5fb61d58f2defed7 bfnv=f6b259a749d85cd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=698 s=64 bp=80 pf=0 fnv=0e6a17680be4499e bfnv=43dbd535f784357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=699 s=64 bp=81 pf=0 fnv=71a6fcc59f275388 bfnv=50133b2ceccbec53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=700 s=64 bp=82 pf=0 fnv=990e21915e9a911f bfnv=5b088b73ae18c097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=701 s=64 bp=83 pf=0 fnv=f8b595e4d57565c8 bfnv=75e205af6f79662b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=702 s=64 bp=84 pf=0 fnv=8498167bd9d73ea9 bfnv=02a078131ba0752b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=703 s=64 bp=85 pf=0 fnv=f6e1a4cd5cd5e389 bfnv=a61a793d800ed603 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=704 s=64 bp=86 pf=0 fnv=ddc4d7b0ae366897 bfnv=b6bd52a2d09bb8c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=705 s=64 bp=87 pf=0 fnv=72a86ac32a215d4d bfnv=c1be55d904d4b3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=706 s=64 bp=88 pf=0 fnv=23dce20bc8d29dec bfnv=4f087f15f53108cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=707 s=64 bp=89 pf=0 fnv=fa2db0c3e3ce2f2d bfnv=548ff0d5f6cb15a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=708 s=64 bp=90 pf=0 fnv=234e1b64abebe93d bfnv=f07f9c6ce578ec6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=709 s=64 bp=91 pf=0 fnv=5478e4d23465b95a bfnv=313007f67426db33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=710 s=64 bp=92 pf=0 fnv=71dea62612f2e98d bfnv=5d99fc75be7e7e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=711 s=64 bp=93 pf=0 fnv=1508f99de4d657a4 bfnv=16da9e99d3b17f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=712 s=64 bp=94 pf=0 fnv=edb54daa44ae4aac bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=713 s=64 bp=95 pf=0 fnv=84e3cdda5625e29f bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=714 s=64 bp=96 pf=0 fnv=d726769657fd0953 bfnv=806afdfc5ec728d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=715 s=64 bp=97 pf=0 fnv=d4490430bb846fcd bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=716 s=64 bp=98 pf=0 fnv=8046002da63b4129 bfnv=7ada2e7d7db3285e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=717 s=64 bp=99 pf=0 fnv=53d78abc2b4785f6 bfnv=45e35cb590840367 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=718 s=64 bp=100 pf=0 fnv=be9781605ddeda78 bfnv=503678ec3fc3d9f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=719 s=64 bp=101 pf=0 fnv=1c5f01812e3a0d53 bfnv=005e7310e7afe283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=720 s=64 bp=102 pf=0 fnv=3d934a0a36c00116 bfnv=4d82e66e452cad43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=721 s=64 bp=103 pf=0 fnv=5f1fbe89433d3304 bfnv=52e00049469529c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=722 s=64 bp=104 pf=0 fnv=817bfbc114fbc917 bfnv=1e251f4a3fcd8f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=723 s=64 bp=105 pf=0 fnv=f0adec202c63c43b bfnv=ee54a5499e752ec3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=724 s=64 bp=106 pf=0 fnv=d40c569759500d69 bfnv=bff2a0701d5b3b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=725 s=64 bp=107 pf=0 fnv=72c611e96db1e4cb bfnv=8a05173584888ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=726 s=64 bp=108 pf=0 fnv=339210e5fb596788 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=727 s=64 bp=109 pf=0 fnv=7ab8413fb889c643 bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=728 s=64 bp=110 pf=0 fnv=fa47a04c362d5f6d bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=729 s=64 bp=111 pf=0 fnv=9874a7a270d8274b bfnv=34cf6fa2159279b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=730 s=64 bp=112 pf=0 fnv=b24a3033bd6a7fd4 bfnv=4878638cfe2987fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=731 s=64 bp=113 pf=0 fnv=b9b240659cfaf0e4 bfnv=e339de28883b4cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=732 s=64 bp=114 pf=0 fnv=010f5881af837eb9 bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=733 s=64 bp=115 pf=0 fnv=22342f85535c4c78 bfnv=67a28e10a51d5f7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=734 s=64 bp=116 pf=0 fnv=60f4660e21077812 bfnv=ce40848dbd1e9df6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=735 s=64 bp=117 pf=0 fnv=19e03a13b0b72f09 bfnv=d5352eaecd3c2c43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=736 s=64 bp=118 pf=0 fnv=03885560527d2e29 bfnv=8167a5ecb4a318a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=737 s=64 bp=119 pf=0 fnv=26a447f7b05d7631 bfnv=dcc2eb5a85b317e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=738 s=64 bp=120 pf=0 fnv=dc9fe269ec30c5cc bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=739 s=64 bp=121 pf=0 fnv=d68573eb526c1c71 bfnv=7278f308ade58a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=740 s=64 bp=122 pf=0 fnv=55710fd29852b2d6 bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=741 s=64 bp=123 pf=0 fnv=2d16536a49da5c5a bfnv=8145297fa65083e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=742 s=64 bp=124 pf=0 fnv=a777e08ccacafb3c bfnv=85ab8d7e25929323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=743 s=64 bp=125 pf=0 fnv=a84e6ca72ac05b5a bfnv=aa51e079f642e343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=744 s=64 bp=126 pf=0 fnv=c725eaa29f323202 bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=745 s=64 bp=127 pf=0 fnv=d7d136e0f700aab0 bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=746 s=64 bp=128 pf=0 fnv=65e23b190d29cf1f bfnv=63d29a311284b1f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=747 s=64 bp=129 pf=0 fnv=4885dc181270f0e6 bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=748 s=64 bp=130 pf=0 fnv=9ac1272777d760c8 bfnv=4fa9f2268d693aa0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=749 s=64 bp=131 pf=0 fnv=3769c30b1f9e8873 bfnv=6447426bdd41a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=750 s=64 bp=132 pf=0 fnv=bdc1e1ae7f3197d6 bfnv=d58c3f06aea5aa0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=751 s=64 bp=133 pf=0 fnv=b2fc2d03f3f9f07c bfnv=790d789751dc20b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=752 s=64 bp=134 pf=0 fnv=b042672b6148780b bfnv=3e0d37f2b328bf55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=753 s=64 bp=135 pf=0 fnv=c5ec92462618a704 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=754 s=4 bp=0 pf=0 fnv=dfb9035c4aab2923 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=755 s=4 bp=1 pf=0 fnv=dfb9035c4aab2923 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=756 s=4 bp=2 pf=0 fnv=dfb9035c4aab2923 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=757 s=4 bp=3 pf=0 fnv=dfb9035c4aab2923 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=758 s=4 bp=4 pf=0 fnv=18ddb2fd3d2fcdf8 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=759 s=4 bp=133 pf=0 fnv=f30d4c959674dd17 bfnv=9c199e4d4fd9d5a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=760 s=4 bp=134 pf=0 fnv=df1ba06198b6b4a2 bfnv=1b3f77bc8b1a89d1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=761 s=4 bp=135 pf=0 fnv=dfb9035c4aab2923 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=762 s=5 bp=0 pf=0 fnv=1507675661bc59f1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=763 s=5 bp=1 pf=0 fnv=1507675661bc59f1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=764 s=5 bp=2 pf=0 fnv=1507675661bc59f1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=765 s=5 bp=3 pf=0 fnv=1507675661bc59f1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=766 s=5 bp=4 pf=0 fnv=dc33567bac862222 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=767 s=5 bp=133 pf=0 fnv=35b3ccfc7d9929ed bfnv=e37626c35589c4f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=768 s=5 bp=134 pf=0 fnv=544f0c6b7e947491 bfnv=f912c2dc9bee1c3e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=769 s=5 bp=135 pf=0 fnv=1507675661bc59f1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=770 s=6 bp=0 pf=0 fnv=1c346794f867c3fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=771 s=6 bp=1 pf=0 fnv=1c346794f867c3fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=772 s=6 bp=2 pf=0 fnv=1c346794f867c3fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=773 s=6 bp=3 pf=0 fnv=1c346794f867c3fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=774 s=6 bp=4 pf=0 fnv=c9392bb69cdabe83 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=775 s=6 bp=133 pf=0 fnv=42b6ad19e013ed3a bfnv=9a8b95f11a149357 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=776 s=6 bp=134 pf=0 fnv=5c3329dfdae90379 bfnv=9b2d625ae1c61dbb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=777 s=6 bp=135 pf=0 fnv=1c346794f867c3fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=778 s=7 bp=0 pf=0 fnv=d5269d9f2369ec29 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=779 s=7 bp=1 pf=0 fnv=d5269d9f2369ec29 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=780 s=7 bp=2 pf=0 fnv=d5269d9f2369ec29 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=781 s=7 bp=3 pf=0 fnv=d5269d9f2369ec29 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=782 s=7 bp=4 pf=0 fnv=b8cc7410a2042f05 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=783 s=7 bp=133 pf=0 fnv=372228e9f865f11c bfnv=ae9ffc6a2f3ec608 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=784 s=7 bp=134 pf=0 fnv=a6f3669a10e665e3 bfnv=3ea1e8e46e8ea0f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=785 s=7 bp=135 pf=0 fnv=d5269d9f2369ec29 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=786 s=8 bp=0 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=787 s=8 bp=1 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=788 s=8 bp=2 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=789 s=8 bp=3 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=790 s=8 bp=4 pf=0 fnv=20cf4ce794c0fa71 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=791 s=8 bp=133 pf=0 fnv=2a0015b84fa386ed bfnv=707ca638dcce15eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=792 s=8 bp=134 pf=0 fnv=8e86df248e4477c8 bfnv=daef4ceb3fb7359b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=793 s=8 bp=135 pf=0 fnv=562823499459a5d3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=794 s=9 bp=0 pf=0 fnv=6ad5003f07edd0b0 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=795 s=9 bp=1 pf=0 fnv=ebedeb4b26dd27a2 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=796 s=9 bp=2 pf=0 fnv=2609f07b9f4299b8 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=797 s=9 bp=3 pf=0 fnv=8b1f0ccea9e24c47 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=798 s=9 bp=4 pf=0 fnv=bcd48655b5c61171 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=799 s=9 bp=133 pf=0 fnv=6b11029ad9e637e7 bfnv=962a22f31e7db416 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=800 s=9 bp=134 pf=0 fnv=f67374116c8a6357 bfnv=2c9046d6a88e4a0c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=801 s=9 bp=135 pf=0 fnv=b63e72d2073744f2 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=802 s=12 bp=0 pf=0 fnv=5f1c97f8f5cfb1c3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=803 s=12 bp=1 pf=0 fnv=46af69a6f5e6d2d7 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=804 s=12 bp=2 pf=0 fnv=8ba73a984d95404d bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=805 s=12 bp=3 pf=0 fnv=17f3ac2220c267b4 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=806 s=12 bp=4 pf=0 fnv=7d5c827e0dc01915 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=807 s=12 bp=133 pf=0 fnv=3f2155b9bb744edf bfnv=b8230062cdb17604 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=808 s=12 bp=134 pf=0 fnv=0a6e20b6cb95520e bfnv=6e550a7bbbc7cc64 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=809 s=12 bp=135 pf=0 fnv=1ed0cd79e217c210 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=810 s=15 bp=0 pf=0 fnv=6776e5809a501088 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=811 s=15 bp=1 pf=0 fnv=1b28ed4fceed4da0 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=812 s=15 bp=2 pf=0 fnv=6640e135810db548 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=813 s=15 bp=3 pf=0 fnv=62f8c6941a65e6e0 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=814 s=15 bp=4 pf=0 fnv=6e7afa0078edfea5 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=815 s=15 bp=133 pf=0 fnv=9d823ca262f46598 bfnv=0c7dea8a79c8d384 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=816 s=15 bp=134 pf=0 fnv=ea18a3d02dcb7cc6 bfnv=aea6532ffac60615 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=817 s=15 bp=135 pf=0 fnv=4477568aa4b4de3a bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=818 s=16 bp=0 pf=0 fnv=88c74f6b87d6f520 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=819 s=16 bp=1 pf=0 fnv=625f71e98ff60455 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=820 s=16 bp=2 pf=0 fnv=ad0a7410166df68c bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=821 s=16 bp=3 pf=0 fnv=0e28030b23248c58 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=822 s=16 bp=4 pf=0 fnv=469ff22ea52cb4c8 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=823 s=16 bp=133 pf=0 fnv=064a4d9817ea2b76 bfnv=5c2d3554a7e98cc2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=824 s=16 bp=134 pf=0 fnv=351cc8869fb3ba58 bfnv=efd6cbc9fb24a211 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=825 s=16 bp=135 pf=0 fnv=c77720cd54a171b3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=826 s=17 bp=0 pf=0 fnv=5a66e6e42a30c25e bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=827 s=17 bp=1 pf=0 fnv=27bacc32583dbadd bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=828 s=17 bp=2 pf=0 fnv=20cb767b2de2294e bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=829 s=17 bp=3 pf=0 fnv=d6f0aebb645c1da0 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=830 s=17 bp=4 pf=0 fnv=95a0be291df0e866 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=831 s=17 bp=133 pf=0 fnv=64365d4c55b1ba92 bfnv=9b5619b175f9ec64 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=832 s=17 bp=134 pf=0 fnv=85408c67fd8dc712 bfnv=a0aa6317824dc3d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=833 s=17 bp=135 pf=0 fnv=9d9f6f584e0e8d66 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=834 s=31 bp=0 pf=0 fnv=18e6e178a5133dab bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=835 s=31 bp=1 pf=0 fnv=31705bfcced9abe4 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=836 s=31 bp=2 pf=0 fnv=bff7311ec010b529 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=837 s=31 bp=3 pf=0 fnv=cc86e323b471fbf2 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=838 s=31 bp=4 pf=0 fnv=46b77796a2ebfaa9 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=839 s=31 bp=133 pf=0 fnv=bda56de9135ecd59 bfnv=6053ae445b718bbf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=840 s=31 bp=134 pf=0 fnv=ed11336dfed7fbfd bfnv=d5c359333617accf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=841 s=31 bp=135 pf=0 fnv=a783ba964e5af8f0 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=842 s=32 bp=0 pf=0 fnv=7f1733b1e1536017 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=843 s=32 bp=1 pf=0 fnv=f6c865dd3c327b30 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=844 s=32 bp=2 pf=0 fnv=069c6eb219bababb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=845 s=32 bp=3 pf=0 fnv=50e85ae21183b70e bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=846 s=32 bp=4 pf=0 fnv=b3455af4ba5bec53 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=847 s=32 bp=133 pf=0 fnv=050e5d7d5f65186b bfnv=366a966e1ccfacd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=848 s=32 bp=134 pf=0 fnv=dd77173bfa729647 bfnv=5bd083091c584b8e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=849 s=32 bp=135 pf=0 fnv=2acad1159251fd36 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=850 s=33 bp=0 pf=0 fnv=000aae4c1d350f87 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=851 s=33 bp=1 pf=0 fnv=4a07e9ad4629b335 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=852 s=33 bp=2 pf=0 fnv=2f6e411d36e75429 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=853 s=33 bp=3 pf=0 fnv=5d6a81352b49b805 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=854 s=33 bp=4 pf=0 fnv=bdbeaeb2a751d73e bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=855 s=33 bp=133 pf=0 fnv=0021f7df0c579e4a bfnv=085ff27c6210e726 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=856 s=33 bp=134 pf=0 fnv=9613da8d6b19d3cc bfnv=ff252e23430dec2f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=857 s=33 bp=135 pf=0 fnv=d5e5e134fd5b5943 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=858 s=64 bp=0 pf=0 fnv=bc3dd587e0d23ac8 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=859 s=64 bp=1 pf=0 fnv=84359cf79122f641 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=860 s=64 bp=2 pf=0 fnv=fa751907db8234cd bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=861 s=64 bp=3 pf=0 fnv=79210c872247d379 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=862 s=64 bp=4 pf=0 fnv=82930fa8fa8afb0a bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=863 s=64 bp=133 pf=0 fnv=7e6aa91dc76a2979 bfnv=abae63f00fbe7b73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=864 s=64 bp=134 pf=0 fnv=2b9c51221e8e457f bfnv=58187f8afe14af1f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=865 s=64 bp=135 pf=0 fnv=c22e2d1b3e74d96f bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=866 s=4 bp=133 pf=0 fnv=b6c71be89b767bc5 bfnv=b4992e5b9273758e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=867 s=4 bp=133 pf=1 fnv=3c0846f1517147a2 bfnv=c2048596ec79d42b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=868 s=4 bp=133 pf=2 fnv=508e52df7a7bd5ef bfnv=7100d7e5ea1a1cad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=869 s=4 bp=133 pf=3 fnv=2cf7ee6223503e8f bfnv=6701daf2247ac8ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=870 s=4 bp=133 pf=4 fnv=9ebf57330bd231d2 bfnv=6cb71ad359076736 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=871 s=5 bp=133 pf=0 fnv=19fff7121b1da38b bfnv=5158f4accda0816d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=872 s=5 bp=133 pf=1 fnv=8ff6282b660005c8 bfnv=a65ce57f82d419b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=873 s=5 bp=133 pf=2 fnv=1d8f41e5c7ded662 bfnv=64550e0027a43ac0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=874 s=5 bp=133 pf=3 fnv=ab5c25f4b1c070d1 bfnv=a2c82647966327e4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=875 s=5 bp=133 pf=4 fnv=e279d524abf77529 bfnv=4e9f8c320e6fe16c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=876 s=6 bp=133 pf=0 fnv=7791c9972d324fd5 bfnv=e8526558dc85ace4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=877 s=6 bp=133 pf=1 fnv=af531a862caba7e3 bfnv=f65abe855bf30e62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=878 s=6 bp=133 pf=2 fnv=cd572dc1b12ca525 bfnv=64a3bb36f18f3507 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=879 s=6 bp=133 pf=3 fnv=3ff60f49a8ea5f64 bfnv=99128f53d780c003 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=880 s=6 bp=133 pf=4 fnv=203c46c8458f3181 bfnv=a025ff22e521d500 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=881 s=7 bp=133 pf=0 fnv=d9b4c10257518b8c bfnv=0c24034a0d4b8da9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=882 s=7 bp=133 pf=1 fnv=b09b70a86e159ac4 bfnv=33933ff85ab8c933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=883 s=7 bp=133 pf=2 fnv=599b758ce3ec4791 bfnv=c496fa01557a3feb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=884 s=7 bp=133 pf=3 fnv=46efb1e42ad17fa8 bfnv=66c93eb36d08544a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=885 s=7 bp=133 pf=4 fnv=648aa88f4d352fd9 bfnv=668377ad7ce59253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=886 s=8 bp=133 pf=0 fnv=b96a849362b2ff3b bfnv=36027825d7ed3313 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=887 s=8 bp=133 pf=1 fnv=6cf09c61bec30410 bfnv=e0911f137a4b324c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=888 s=8 bp=133 pf=2 fnv=9d7c7878979eb91c bfnv=ae92618b84ce25b2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=889 s=8 bp=133 pf=3 fnv=1d37a1a9f38ffdbf bfnv=b7ab89bb9aa9bb74 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=890 s=8 bp=133 pf=4 fnv=dd69756ed5927e8b bfnv=7b8c8fac9be7df52 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=891 s=9 bp=133 pf=0 fnv=63ed2acff9c32848 bfnv=df6ec6eb3ebad72f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=892 s=9 bp=133 pf=1 fnv=b6d22540f31b8587 bfnv=ce2679b54a8f2b7a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=893 s=9 bp=133 pf=2 fnv=924eeb4da2551fe6 bfnv=8aac4e4cc3fdbf7d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=894 s=9 bp=133 pf=3 fnv=366c0f85c51203c9 bfnv=6d5a525cc22f182e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=895 s=9 bp=133 pf=4 fnv=6a87e6c6d37282ff bfnv=72f7641ad097810d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=896 s=12 bp=133 pf=0 fnv=e1934dba3e73f2e3 bfnv=718617ef8354a05f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=897 s=12 bp=133 pf=1 fnv=381925b43cfbbc38 bfnv=4bcb8df5d2a78627 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=898 s=12 bp=133 pf=2 fnv=7b5fd4b056a5c250 bfnv=d123a495ab44808f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=899 s=12 bp=133 pf=3 fnv=8e710d13e3875b89 bfnv=16fc294fe0021467 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=900 s=12 bp=133 pf=4 fnv=f247990b6c3bdfa9 bfnv=ba49e6b2db437f34 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=901 s=15 bp=133 pf=0 fnv=890ac5e0eb8b0b55 bfnv=035f51830656f87c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=902 s=15 bp=133 pf=1 fnv=279ae38910e544d1 bfnv=6af95723c9d2b51b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=903 s=15 bp=133 pf=2 fnv=c9ad472bdfe63426 bfnv=983ab1176e3d3c7a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=904 s=15 bp=133 pf=3 fnv=5bfd0adf27ab025b bfnv=3af3cc667336cc02 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=905 s=15 bp=133 pf=4 fnv=42cb0601c9746552 bfnv=5e9ccadedb0b201b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=906 s=16 bp=133 pf=0 fnv=f97acc61a6f82484 bfnv=7525ea515a6119e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=907 s=16 bp=133 pf=1 fnv=4d5cd760599dbc80 bfnv=d97f9795bfc32b93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=908 s=16 bp=133 pf=2 fnv=ff9bd5f67ea21dce bfnv=45478de855283275 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=909 s=16 bp=133 pf=3 fnv=7d992006fcbc7cbe bfnv=db734a1231200ce4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=910 s=16 bp=133 pf=4 fnv=332c557a5d833a99 bfnv=bacc1bd347700433 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=911 s=17 bp=133 pf=0 fnv=8c645dc1c95f8e56 bfnv=0d4eef766065e3ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=912 s=17 bp=133 pf=1 fnv=282d56541d2bbf46 bfnv=a3571ddd2d0a6e9f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=913 s=17 bp=133 pf=2 fnv=5c39b6866a02e7e7 bfnv=adc808a2964b9e3e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=914 s=17 bp=133 pf=3 fnv=701e6591ab9de0bb bfnv=a92b201adaf87c8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=915 s=17 bp=133 pf=4 fnv=7c5b3edb7880c3e0 bfnv=baeadfe85baf1048 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=916 s=31 bp=133 pf=0 fnv=817d7a7dddca7df7 bfnv=7350efc308eed659 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=917 s=31 bp=133 pf=1 fnv=01a29f4bd9022199 bfnv=0a4d576b84ab4fd3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=918 s=31 bp=133 pf=2 fnv=50901f88cf68e6ef bfnv=082e89c1dc1708d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=919 s=31 bp=133 pf=3 fnv=828317aca477256f bfnv=6be8c9279b062d54 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=920 s=31 bp=133 pf=4 fnv=eda10c0feda79f03 bfnv=c79a8384cbbbf85c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=921 s=32 bp=133 pf=0 fnv=10b349f998d4147f bfnv=ab15df469eea9202 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=922 s=32 bp=133 pf=1 fnv=0727ea6ac25440fb bfnv=6bffde91df6d27a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=923 s=32 bp=133 pf=2 fnv=b84ded2f042cb410 bfnv=977a69bb2bf7a737 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=924 s=32 bp=133 pf=3 fnv=c8e5a7a7907e4aba bfnv=108db19f5a12f7ea b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=925 s=32 bp=133 pf=4 fnv=9beda01182a3559e bfnv=f5907090d2cee838 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=926 s=33 bp=133 pf=0 fnv=3be38b817aa0d199 bfnv=9edbd1b3a1aad79f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=927 s=33 bp=133 pf=1 fnv=a3f5d780b31b4d1e bfnv=60c696def03e4bd8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=928 s=33 bp=133 pf=2 fnv=da470d0d5581e4cc bfnv=60bc24b1d95e9039 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=929 s=33 bp=133 pf=3 fnv=6de8583d77afc459 bfnv=72ffa516575d0982 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=930 s=33 bp=133 pf=4 fnv=28e697b4669865a7 bfnv=4f91915f9ae6643e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=931 s=64 bp=133 pf=0 fnv=fccb73f7820b3a28 bfnv=b18dd527ab41b095 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=932 s=64 bp=133 pf=1 fnv=fbbf1957138d6a85 bfnv=f8e09a4c4b2e957c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=933 s=64 bp=133 pf=2 fnv=81375081f382e395 bfnv=2983d24532496c1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=934 s=64 bp=133 pf=3 fnv=1b335c44b38bcd56 bfnv=e750a70eab2e4b49 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=935 s=64 bp=133 pf=4 fnv=02ac899208deb0d9 bfnv=c3caa01fdff7ddbb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=936 s=16 bp=0 pf=0 fnv=39539e09d2c9f5c5 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=937 s=16 bp=0 pf=1 fnv=3d28afc39f09d4b3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=938 s=16 bp=0 pf=2 fnv=91ebd02922ffc6fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=939 s=16 bp=0 pf=3 fnv=9de2f28f35db2633 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=940 s=16 bp=0 pf=4 fnv=80bdce803fda416b bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=941 s=16 bp=1 pf=0 fnv=c15184d51908d96f bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=942 s=16 bp=1 pf=1 fnv=3d28afc39f09d4b3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=943 s=16 bp=1 pf=2 fnv=91ebd02922ffc6fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=944 s=16 bp=1 pf=3 fnv=9de2f28f35db2633 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=945 s=16 bp=1 pf=4 fnv=80bdce803fda416b bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=946 s=16 bp=2 pf=0 fnv=b1ee9e9428d003f4 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=947 s=16 bp=2 pf=1 fnv=3d28afc39f09d4b3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=948 s=16 bp=2 pf=2 fnv=91ebd02922ffc6fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=949 s=16 bp=2 pf=3 fnv=9de2f28f35db2633 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=950 s=16 bp=2 pf=4 fnv=80bdce803fda416b bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=951 s=16 bp=3 pf=0 fnv=9cb9c6f103239b75 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=952 s=16 bp=3 pf=1 fnv=3d28afc39f09d4b3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=953 s=16 bp=3 pf=2 fnv=91ebd02922ffc6fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=954 s=16 bp=3 pf=3 fnv=9de2f28f35db2633 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=955 s=16 bp=3 pf=4 fnv=80bdce803fda416b bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=956 s=16 bp=4 pf=0 fnv=c9cd94850ac7bd9e bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=957 s=16 bp=4 pf=1 fnv=534ac0c00ed0d031 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=958 s=16 bp=4 pf=2 fnv=e332f49b8858a5c9 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=959 s=16 bp=4 pf=3 fnv=c50ed12f18c3e3f1 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=960 s=16 bp=4 pf=4 fnv=0a0987fc383fa509 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=961 s=16 bp=133 pf=0 fnv=5500e619e24260c7 bfnv=0bae6ee89b3c928a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=962 s=16 bp=133 pf=1 fnv=a387ca425c721656 bfnv=096350b14f605586 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=963 s=16 bp=133 pf=2 fnv=af7ebec5114b6246 bfnv=0e7957d373750feb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=964 s=16 bp=133 pf=3 fnv=62421c0638d04903 bfnv=7d551b9b6ed10cf1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=965 s=16 bp=133 pf=4 fnv=28f3b026d3e7f809 bfnv=b7de14d3cde4aa13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=966 s=16 bp=134 pf=0 fnv=ddabef4cfbf7eedc bfnv=a5b17725e3e65e9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=967 s=16 bp=134 pf=1 fnv=ec7d623f6a9f4d71 bfnv=bffaef897f9abe50 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=968 s=16 bp=134 pf=2 fnv=6a978e650e241d60 bfnv=22f453adf061ef15 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=969 s=16 bp=134 pf=3 fnv=779d2ed862e3731c bfnv=ba4c0e145aebd900 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=970 s=16 bp=134 pf=4 fnv=f13c322ec23eebb5 bfnv=be95595a3d4a165a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=971 s=16 bp=135 pf=0 fnv=12f604ef7123f7e2 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=972 s=16 bp=135 pf=1 fnv=3d28afc39f09d4b3 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=973 s=16 bp=135 pf=2 fnv=91ebd02922ffc6fb bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=974 s=16 bp=135 pf=3 fnv=9de2f28f35db2633 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=975 s=16 bp=135 pf=4 fnv=80bdce803fda416b bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=976 s=33 bp=33 pf=3 fnv=39815dd7a70a1689 bfnv=0f0f96ca5ff2dbeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=977 s=33 bp=122 pf=4 fnv=a3fc215c83ea0bd6 bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=978 s=15 bp=110 pf=3 fnv=6e3fe180fc48bf41 bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=979 s=9 bp=52 pf=1 fnv=5470114fd905ef46 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=980 s=64 bp=75 pf=4 fnv=89ce6ceaf66f320b bfnv=1ac10039d35af643 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=981 s=7 bp=130 pf=0 fnv=0206861811bd1a30 bfnv=4fa9f2268d693aa0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=982 s=7 bp=12 pf=3 fnv=7a4154f5849c37e1 bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=983 s=16 bp=125 pf=1 fnv=bcafde40bd95a89b bfnv=aa51e079f642e343 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=984 s=7 bp=59 pf=3 fnv=f3ea995906ccfa62 bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=985 s=6 bp=97 pf=1 fnv=64a931019165b6b0 bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=986 s=4 bp=0 pf=3 fnv=dfb9035c4aab2923 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=987 s=12 bp=34 pf=1 fnv=883c346f5335be8d bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=988 s=5 bp=42 pf=1 fnv=e9195771b6b2a8d5 bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=989 s=12 bp=72 pf=0 fnv=e8346f305fe26b1c bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=990 s=15 bp=22 pf=4 fnv=a10db1fd80dea689 bfnv=38fb878564c1e943 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=991 s=64 bp=16 pf=1 fnv=336d492b370bcc41 bfnv=f2732eea33776786 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=992 s=15 bp=31 pf=1 fnv=f4502917c2ff52ad bfnv=f289ebbdb659ba27 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=993 s=5 bp=18 pf=2 fnv=e3fc34a7a2212b99 bfnv=5a4a9b2f362ccc6a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=994 s=31 bp=73 pf=1 fnv=1a37d6fb20e59b49 bfnv=1ca4585e90087283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=995 s=15 bp=135 pf=1 fnv=7a463b61ace593c9 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=996 s=64 bp=113 pf=0 fnv=9fb0d8fe022c2afc bfnv=e339de28883b4cf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=997 s=5 bp=59 pf=3 fnv=1bc1441bc06ae512 bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=998 s=16 bp=94 pf=1 fnv=7a5b8ed946cf8c63 bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=999 s=16 bp=109 pf=2 fnv=81cc806a8725d883 bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1000 s=9 bp=95 pf=1 fnv=d37925263c00e6a5 bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1001 s=16 bp=41 pf=3 fnv=3fb924c896b0b233 bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1002 s=31 bp=37 pf=2 fnv=9c8f757ae1015616 bfnv=cc0ad531dbb38a83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1003 s=9 bp=40 pf=3 fnv=6379f88c5f70b4f1 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1004 s=9 bp=114 pf=0 fnv=915ca7b4ab9b85bf bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1005 s=17 bp=12 pf=1 fnv=122daed0f41d9b19 bfnv=564c65ae47291383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1006 s=32 bp=60 pf=3 fnv=c520025949cc0d1b bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1007 s=7 bp=107 pf=0 fnv=9e90db1b6d49dd85 bfnv=8a05173584888ee3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1008 s=8 bp=110 pf=1 fnv=e03a5d8354ccc045 bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1009 s=16 bp=57 pf=1 fnv=1fbf5ea3b169d333 bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1010 s=6 bp=87 pf=4 fnv=c890e368f1f8a244 bfnv=c1be55d904d4b3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1011 s=4 bp=100 pf=0 fnv=6a1824513f4c393f bfnv=503678ec3fc3d9f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1012 s=8 bp=97 pf=3 fnv=d808bbe778c89393 bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1013 s=32 bp=48 pf=0 fnv=b5e3bbe8be2d6381 bfnv=a16bbe345f29471b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1014 s=15 bp=127 pf=1 fnv=68dec5d9fc81fd4d bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1015 s=5 bp=44 pf=3 fnv=e8b8c6b1018aec71 bfnv=41aab8130be1a8a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1016 s=4 bp=35 pf=0 fnv=f1df3d9764e9a86d bfnv=b317faee4101bd97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1017 s=8 bp=43 pf=3 fnv=6165a0aa808e9253 bfnv=5223dca6a96cff63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1018 s=32 bp=52 pf=1 fnv=a1be2dd098168f24 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1019 s=31 bp=60 pf=0 fnv=99a16000d342e047 bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1020 s=5 bp=57 pf=3 fnv=477792f1a155eb88 bfnv=09364c1ffbbb4143 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1021 s=6 bp=40 pf=4 fnv=44d7c66693a4a198 bfnv=692547b8af7dcf43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1022 s=9 bp=65 pf=2 fnv=d4b6aaf979a2d81c bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1023 s=6 bp=19 pf=2 fnv=f1b869dcc5989836 bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1024 s=15 bp=94 pf=2 fnv=52f82818e8f7928a bfnv=4352c4dc5190fb62 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1025 s=17 bp=108 pf=4 fnv=5e4aa7b16c4e9676 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1026 s=33 bp=63 pf=1 fnv=18d4beda11d17b0d bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1027 s=8 bp=50 pf=1 fnv=26f2fd4e94c5e5a4 bfnv=8da6902cb2f30fb6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1028 s=15 bp=69 pf=3 fnv=159266e6cdb16069 bfnv=420abc8e559eb803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1029 s=9 bp=58 pf=2 fnv=4186b1cda477f774 bfnv=c59c9470deaef0e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1030 s=33 bp=39 pf=2 fnv=7302f1c9035aa15c bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1031 s=5 bp=102 pf=1 fnv=a274e602cbbf55fc bfnv=4d82e66e452cad43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1032 s=17 bp=47 pf=0 fnv=7c58311efe894242 bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1033 s=64 bp=120 pf=1 fnv=2dc916eba383c453 bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1034 s=17 bp=71 pf=2 fnv=17c19c86af2a250c bfnv=e6f73f79ae4b5f83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1035 s=9 bp=13 pf=3 fnv=5a0d9ad762f0da79 bfnv=243cd109430f1d43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1036 s=5 bp=10 pf=3 fnv=f0878f8ceab25541 bfnv=8912ea8793700e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1037 s=33 bp=97 pf=3 fnv=ef3df24f0171bc19 bfnv=14e1ed0d2e23ed8b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1038 s=9 bp=47 pf=4 fnv=28a9d8ca33774dfe bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1039 s=17 bp=101 pf=2 fnv=7e849f886186d64c bfnv=005e7310e7afe283 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1040 s=32 bp=60 pf=2 fnv=a6d060b2f21032b3 bfnv=cbd54ef5c1390f23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1041 s=33 bp=80 pf=4 fnv=065c23358ed1295a bfnv=43dbd535f784357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1042 s=9 bp=82 pf=1 fnv=9f4025286452fb39 bfnv=5b088b73ae18c097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1043 s=5 bp=108 pf=1 fnv=bbdb9bed6ef62039 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1044 s=32 bp=121 pf=0 fnv=09d86b185a8e9031 bfnv=7278f308ade58a43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1045 s=17 bp=36 pf=4 fnv=d06f52a9bb6e8b36 bfnv=9d5499ac2d51f2a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1046 s=9 bp=59 pf=4 fnv=42e1a890f24f29a6 bfnv=3ad4f3b95a0d9fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1047 s=17 bp=39 pf=3 fnv=78baa34a9f6ebfa1 bfnv=fa4e83d51c7090c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1048 s=6 bp=8 pf=4 fnv=c262c457dc6645a8 bfnv=b397cf590fa762f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1049 s=7 bp=30 pf=2 fnv=e1f87c9e7bbc9a63 bfnv=489971e5b721a4e2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1050 s=4 bp=111 pf=2 fnv=4eb52b9953ea0234 bfnv=34cf6fa2159279b3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1051 s=15 bp=19 pf=1 fnv=396a000535769d55 bfnv=9355214c65f5c28b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1052 s=16 bp=63 pf=1 fnv=636e77657a684c13 bfnv=72d1b073c5d6e493 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1053 s=16 bp=51 pf=4 fnv=79ac0b4e74121c3b bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1054 s=7 bp=104 pf=4 fnv=28db7e4600957e72 bfnv=1e251f4a3fcd8f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1055 s=9 bp=129 pf=4 fnv=333276c991b50b46 bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1056 s=17 bp=65 pf=3 fnv=fa50a9c909543479 bfnv=d832490a1c6ef153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1057 s=6 bp=34 pf=3 fnv=620f70e392cd18af bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1058 s=12 bp=6 pf=2 fnv=ae655c2c90b03907 bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1059 s=5 bp=103 pf=1 fnv=2c0aa0823f0e4275 bfnv=52e00049469529c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1060 s=16 bp=42 pf=1 fnv=38ab4b0306faed73 bfnv=89b846a82261e853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1061 s=64 bp=120 pf=2 fnv=5a1de1c83455f9ab bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1062 s=31 bp=110 pf=2 fnv=a740387bf95e4dc6 bfnv=4a17ea6a33d8a123 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1063 s=8 bp=34 pf=1 fnv=3c62ce0367c7ba0d bfnv=0fa159011b3890ba b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1064 s=16 bp=54 pf=3 fnv=8df7624e001e7ff3 bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1065 s=32 bp=129 pf=2 fnv=34546685c81a208b bfnv=aa0961c5af513253 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1066 s=32 bp=41 pf=0 fnv=7158b39f5aa1c649 bfnv=0eec9e53347dd6c3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1067 s=5 bp=6 pf=3 fnv=821c2b250af57309 bfnv=cfc29f5635151303 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1068 s=15 bp=118 pf=2 fnv=0e7ef7f987cc5e86 bfnv=8167a5ecb4a318a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1069 s=7 bp=45 pf=2 fnv=befce1d8bf160d32 bfnv=bffe83d6f978e363 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1070 s=7 bp=1 pf=2 fnv=d5269d9f2369ec29 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1071 s=15 bp=51 pf=0 fnv=53004ef5cc9eaf6f bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1072 s=7 bp=106 pf=4 fnv=6b35b8a46d01f28a bfnv=bff2a0701d5b3b53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1073 s=12 bp=91 pf=3 fnv=f8931d8593940733 bfnv=313007f67426db33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1074 s=9 bp=61 pf=2 fnv=8e795ea13503a40c bfnv=09f94cc3b63e6243 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1075 s=33 bp=84 pf=3 fnv=f64f6cad97408301 bfnv=02a078131ba0752b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1076 s=16 bp=109 pf=4 fnv=309ab034d4316c83 bfnv=3c2560a3e6f8a3a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1077 s=12 bp=126 pf=0 fnv=6519fa16366e4893 bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1078 s=31 bp=122 pf=4 fnv=f4440181967beb69 bfnv=8f5b0121b5591b63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1079 s=32 bp=72 pf=4 fnv=525c153a2704443b bfnv=7461321e1d4f7a63 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1080 s=17 bp=54 pf=4 fnv=188e215ae0437466 bfnv=ecfe26907a4d25a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1081 s=31 bp=95 pf=4 fnv=8ac8b35d1cfdaeb9 bfnv=2cb301a4a1dc87ef b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1082 s=17 bp=108 pf=3 fnv=d2502520b36a7c31 bfnv=1decbace8b3b8063 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1083 s=9 bp=120 pf=3 fnv=2ac0614b552d3f41 bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1084 s=8 bp=9 pf=3 fnv=854ad867e20206b3 bfnv=57b5a78b67b22a03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1085 s=6 bp=120 pf=4 fnv=919c2ebf88748b5d bfnv=361a9c6948861183 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1086 s=15 bp=47 pf=1 fnv=1eb50a2d2447c11d bfnv=62394350f4e58c13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1087 s=12 bp=127 pf=4 fnv=e9485c448887ab83 bfnv=8ecbefdf42670f13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1088 s=16 bp=67 pf=0 fnv=3d4168745bce31ea bfnv=8db374ce09d88323 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1089 s=6 bp=17 pf=3 fnv=ba8a9050c2de144e bfnv=c9d987326aef7953 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1090 s=32 bp=126 pf=3 fnv=f164145d80251268 bfnv=0bc108bede0734e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1091 s=4 bp=51 pf=1 fnv=6a4e42269374bf32 bfnv=8c203a0ad684b3fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1092 s=32 bp=92 pf=3 fnv=de9fb317528bbdf3 bfnv=5d99fc75be7e7e13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1093 s=15 bp=52 pf=1 fnv=95de4416c7571412 bfnv=7801a5406573a693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1094 s=8 bp=114 pf=1 fnv=59182fdf659358f3 bfnv=4c61381b7a229451 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1095 s=4 bp=90 pf=2 fnv=72fb20084e99da6a bfnv=f07f9c6ce578ec6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx_init c=1096 ptr=1
put c=1097 s=16 bp=133 pf=0 fnv=af3ab570781249d4 bfnv=f954e4d02c0da424 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1098 s=9 bp=1 pf=2 fnv=ddfb4a70d585ce14 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1099 s=17 bp=2 pf=3 fnv=2ae1fc4dea7a42e1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1100 s=5 bp=135 pf=4 fnv=1507675661bc59f1 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1101 s=33 bp=0 pf=0 fnv=7834e4458ae79097 bfnv=c75c2c88b9b28983 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
put c=1102 s=64 bp=4 pf=1 fnv=801ee48c611e5831 bfnv=1769e4243f4f36e3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
"#;

#[test]
fn c_oracle_transcript_matches() {
    let mut t = Transcript::new();
    run_all_cases(&mut t);
    let got: Vec<&str> = t.out.lines().collect();
    let want: Vec<&str> = ORACLE_TRANSCRIPT.lines().collect();
    assert_eq!(
        got.len(),
        want.len(),
        "transcript line count: got {} want {}",
        got.len(),
        want.len()
    );
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g, w,
            "transcript mismatch at line {i}:\n got: {g}\nwant: {w}"
        );
    }
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 oracle
// ---------------------------------------------------------------------------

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

fn version_output(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Real-FFmpeg oracle validation: version, hq_hqa decoder presence, the
/// `-cpuflags 0` C-path flag, and a functional end-to-end HQ sample decode.
#[test]
fn system_ffmpeg_91_oracle() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    assert!(
        version.contains("9.1"),
        "expected FFmpeg 9.1, got: {version}"
    );

    let decoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&decoders.stdout);
    assert!(
        decoders
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some("hq_hqa")),
        "hq_hqa decoder missing from oracle ffmpeg:\n{decoders}"
    );

    // `-cpuflags 0` selects the plain C path (the path this module ports).
    let cf = Command::new(&ffmpeg)
        .args(["-cpuflags", "0", "-version"])
        .output()
        .expect("ffmpeg -cpuflags 0 -version");
    assert!(
        cf.status.success(),
        "ffmpeg -cpuflags 0 failed: {}",
        String::from_utf8_lossy(&cf.stderr)
    );

    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        assert!(
            pv.contains("9.1"),
            "expected FFmpeg 9.1 ffprobe, got: {pv}"
        );
    }
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 end-to-end HQ sample decode
//
// `hq_idct_put` has no CLI surface, but the whole HQ decoder is reachable:
// wrap the FATE `hq_packets.bin` fixtures (shared with
// `oracle_video_batch7.rs`) in a minimal AVI (`CUVC` fourcc, see
// `libavformat/riff.c`) and decode with the live `ffmpeg -cpuflags 0`. The
// per-frame rawvideo MD5s must equal the stored `hq_frames.md5`, which
// pins the exact C path this module ports.
// ---------------------------------------------------------------------------

fn le32(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

fn le16(v: u16) -> [u8; 2] {
    v.to_le_bytes()
}

/// RIFF chunk: fourcc + u32 size + data, padded to even.
fn avi_chunk(fcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(fcc);
    out.extend_from_slice(&le32(data.len() as u32));
    out.extend_from_slice(data);
    if data.len() % 2 != 0 {
        out.push(0);
    }
    out
}

/// RIFF LIST: `LIST` + u32 size + kind + data, padded to even.
fn avi_list(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(kind);
    body.extend_from_slice(data);
    let mut out = Vec::new();
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&le32(body.len() as u32));
    out.extend_from_slice(&body);
    if body.len() % 2 != 0 {
        out.push(0);
    }
    out
}

/// Split `u32 count`, `count` x `u32 size`, payload blob (same layout as
/// `oracle_video_batch7.rs`).
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4, "packet blob too short");
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    assert!(blob.len() >= 4 + 4 * count, "packet blob truncated");
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::with_capacity(count);
    for s in sizes {
        assert!(off + s <= blob.len(), "packet payload truncated");
        out.push(blob[off..off + s].to_vec());
        off += s;
    }
    assert_eq!(off, blob.len(), "trailing packet bytes");
    out
}

/// Build a minimal single-stream AVI (`vids` / `CUVC`) around `packets`.
fn build_hq_avi(packets: &[Vec<u8>], w: usize, h: usize) -> Vec<u8> {
    let n = packets.len();
    let maxsz = packets.iter().map(Vec::len).max().unwrap_or(0);

    let mut avih = Vec::new();
    avih.extend_from_slice(&le32(40000)); // dwMicroSecPerFrame (25 fps)
    avih.extend_from_slice(&le32(0)); // dwMaxBytesPerSec
    avih.extend_from_slice(&le32(0)); // dwPaddingGranularity
    avih.extend_from_slice(&le32(0x10)); // dwFlags: AVIF_HASINDEX
    avih.extend_from_slice(&le32(n as u32)); // dwTotalFrames
    avih.extend_from_slice(&le32(0)); // dwInitialFrames
    avih.extend_from_slice(&le32(1)); // dwStreams
    avih.extend_from_slice(&le32(maxsz as u32)); // dwSuggestedBufferSize
    avih.extend_from_slice(&le32(w as u32)); // dwWidth
    avih.extend_from_slice(&le32(h as u32)); // dwHeight
    for _ in 0..4 {
        avih.extend_from_slice(&le32(0)); // dwReserved
    }
    assert_eq!(avih.len(), 56);

    let mut strh = Vec::new();
    strh.extend_from_slice(b"vids"); // fccType
    strh.extend_from_slice(b"CUVC"); // fccHandler (HQ/HQA, riff.c)
    strh.extend_from_slice(&le32(0)); // dwFlags
    strh.extend_from_slice(&le16(0)); // wPriority
    strh.extend_from_slice(&le16(0)); // wLanguage
    strh.extend_from_slice(&le32(0)); // dwInitialFrames
    strh.extend_from_slice(&le32(1)); // dwScale
    strh.extend_from_slice(&le32(25)); // dwRate
    strh.extend_from_slice(&le32(0)); // dwStart
    strh.extend_from_slice(&le32(n as u32)); // dwLength
    strh.extend_from_slice(&le32(maxsz as u32)); // dwSuggestedBufferSize
    strh.extend_from_slice(&le32(u32::MAX)); // dwQuality
    strh.extend_from_slice(&le32(0)); // dwSampleSize
    strh.extend_from_slice(&0i16.to_le_bytes()); // rcFrame.left
    strh.extend_from_slice(&0i16.to_le_bytes()); // rcFrame.top
    strh.extend_from_slice(&(w as i16).to_le_bytes()); // rcFrame.right
    strh.extend_from_slice(&(h as i16).to_le_bytes()); // rcFrame.bottom
    assert_eq!(strh.len(), 56);

    let mut strf = Vec::new();
    strf.extend_from_slice(&le32(40)); // biSize
    strf.extend_from_slice(&(w as i32).to_le_bytes()); // biWidth
    strf.extend_from_slice(&(h as i32).to_le_bytes()); // biHeight
    strf.extend_from_slice(&le16(1)); // biPlanes
    strf.extend_from_slice(&le16(24)); // biBitCount
    strf.extend_from_slice(b"CUVC"); // biCompression
    strf.extend_from_slice(&le32((w * h * 2) as u32)); // biSizeImage (yuv422p)
    strf.extend_from_slice(&le32(0)); // biXPelsPerMeter
    strf.extend_from_slice(&le32(0)); // biYPelsPerMeter
    strf.extend_from_slice(&le32(0)); // biClrUsed
    strf.extend_from_slice(&le32(0)); // biClrImportant
    assert_eq!(strf.len(), 40);

    let mut strl_data = avi_chunk(b"strh", &strh);
    strl_data.extend_from_slice(&avi_chunk(b"strf", &strf));
    let strl = avi_list(b"strl", &strl_data);
    let mut hdrl_data = avi_chunk(b"avih", &avih);
    hdrl_data.extend_from_slice(&strl);
    let hdrl = avi_list(b"hdrl", &hdrl_data);

    let mut movi_data = Vec::new();
    let mut idx = Vec::new();
    let mut offset = 4usize; // chunk offset relative to the 'movi' fourcc
    for p in packets {
        idx.extend_from_slice(b"00dc");
        idx.extend_from_slice(&le32(0x10)); // AVIIF_KEYFRAME
        idx.extend_from_slice(&le32(offset as u32));
        idx.extend_from_slice(&le32(p.len() as u32));
        let c = avi_chunk(b"00dc", p);
        offset += c.len();
        movi_data.extend_from_slice(&c);
    }
    let movi = avi_list(b"movi", &movi_data);
    let idx1 = avi_chunk(b"idx1", &idx);

    let mut body = Vec::new();
    body.extend_from_slice(b"AVI ");
    body.extend_from_slice(&hdrl);
    body.extend_from_slice(&movi);
    body.extend_from_slice(&idx1);
    let mut riff = Vec::new();
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&le32(body.len() as u32));
    riff.extend_from_slice(&body);
    riff
}

fn md5_hex(data: &[u8]) -> String {
    let d = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for &b in &d {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

/// Live FFmpeg 9.1 end-to-end HQ decode: minimal AVI around the FATE
/// `hq_packets.bin`, decoded with `-cpuflags 0`, every frame MD5 must
/// equal `hq_frames.md5`. Skipped when no non-rustmpeg ffmpeg is on PATH.
#[test]
fn system_ffmpeg_91_hq_sample_decode() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping HQ sample decode");
        return;
    };
    assert!(version.contains("9.1"), "expected FFmpeg 9.1, got: {version}");

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("hq_hqa");
    let blob = std::fs::read(dir.join("hq_packets.bin")).expect("hq_packets.bin");
    let packets = split_packets(&blob);
    let expected = std::fs::read_to_string(dir.join("hq_frames.md5")).expect("hq_frames.md5");
    let expected: Vec<String> = expected.split_whitespace().map(str::to_owned).collect();
    // Geometry from the FATE sample (hq.avi, 720x576 yuv422p, 8 frames).
    let (w, h) = (720usize, 576usize);
    let frame_size = w * h + 2 * (w / 2) * h;
    assert_eq!(packets.len(), expected.len(), "packet/frame count");

    let avi = build_hq_avi(&packets, w, h);
    let tmp = std::env::temp_dir().join(format!("rustmpeg_hq_oracle_{}.avi", std::process::id()));
    std::fs::write(&tmp, &avi).expect("write temp AVI");
    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-cpuflags",
            "0",
            "-i",
            tmp.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv422p",
            "-",
        ])
        .output()
        .expect("ffmpeg HQ decode");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "ffmpeg HQ decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let raw = out.stdout;
    assert_eq!(raw.len() % frame_size, 0, "rawvideo not frame aligned");
    assert_eq!(
        raw.len() / frame_size,
        expected.len(),
        "decoded frame count"
    );
    for (i, want) in expected.iter().enumerate() {
        let frame = &raw[i * frame_size..(i + 1) * frame_size];
        assert_eq!(
            md5_hex(frame),
            *want,
            "HQ frame {i} md5 mismatch (live ffmpeg 9.1 -cpuflags 0)"
        );
    }
}
