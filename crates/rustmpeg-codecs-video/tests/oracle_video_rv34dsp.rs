//! Oracle tests for `rustmpeg_codecs_video::rv34dsp` — literal port of
//! `libavcodec/rv34dsp.c` + `libavcodec/rv34dsp.h` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).** The fixtures were produced by
//!    compiling the *verbatim* release/9.1 `libavcodec/rv34dsp.c` (with the
//!    verbatim `rv34dsp.h` / `h264chroma.h` / `qpeldsp.h` and only
//!    `libavutil/attributes.h` / `libavutil/common.h` stubbed — `av_cold`
//!    empty, `av_clip_uint8` = the upstream `av_clip_uint8_c`) into a
//!    standalone C harness with `gcc -O2 -fwrapv`. The harness runs 933
//!    deterministic cases (strides 4..=64, 24 block patterns incl. all-zero
//!    / all-`i16::MIN` / all-`i16::MAX` / single-nonzero at each of the 16
//!    positions / checkerboard / ramp / random, 5 pixel fills, 21 DC values
//!    incl. `i32::MIN` / `i32::MAX`, a full 65536-value `block[0]` sweep,
//!    and 8 context-dispatch cases through `ff_rv34dsp_init`) and prints a
//!    `<kind> <label> fnv=<FNV-1a 64> b0=<first 8 bytes> last=<last 8 bytes>`
//!    digest line per case, hashing the WHOLE destination buffer (canaries
//!    included) so stray writes are caught. 12 raw byte fixtures with full
//!    input + output buffers are compared byte for byte.
//!
//! 2. **Live FFmpeg 9.1 oracle (runs when a system `ffmpeg` is on `PATH`).**
//!    Walks `PATH`, skipping binaries whose `-version` mentions
//!    `rustmpeg` (the workspace's own CLI can shadow the system one).
//!    These kernels are internal DSP building blocks: the `ffmpeg` /
//!    `ffprobe` CLI exposes no surface that calls them directly (RV30/RV40
//!    are decode-only codecs with no native encoder, and this crate's
//!    RV30/40 decoder is not ported yet), so a differential CLI comparison
//!    is impossible. The live oracle therefore validates the oracle build
//!    itself: version 9.1, presence of the `rv30` / `rv40` decoders (the
//!    only consumers of these kernels), the `-cpuflags 0` C-path flag, and
//!    a functional encode/decode smoke test.
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -I. -o harness harness.c   # harness.c #includes the
//!                                             # verbatim FFmpeg sources
//! ./harness      > transcript.txt             # 933 digest lines
//! ./harness raw  > raw.txt                    # 12 raw hex lines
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

use rustmpeg_codecs_video::rv34dsp::{
    ff_rv34dsp_init, rv34_idct_add_c, rv34_idct_dc_add_c, rv34_inv_transform_dc_noround_c,
    rv34_inv_transform_noround_c, Rv34DspContext,
};

/// Destination buffer size of the digest oracle (matches `DST_SIZE`).
const DST_SIZE: usize = 512;
/// Work-region offset inside the destination buffer (`DST_OFF`).
const DST_OFF: usize = 8;

const STRIDES14: [i32; 14] = [4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 64];
const STRIDES9: [i32; 9] = [4, 5, 8, 9, 16, 17, 32, 33, 64];
const DCS: [i32; 21] = [
    0,
    1,
    -1,
    0x200,
    -0x200,
    0x1000,
    -0x1000,
    32767,
    -32768,
    65535,
    -65536,
    100_000,
    -100_000,
    123_456_789,
    -123_456_789,
    1 << 20,
    -(1 << 20),
    197_000,
    -197_000,
    i32::MAX,
    i32::MIN,
];
const EDGE: [i16; 32] = [
    0, 1, -1, 2, -2, 5, -5, 10, -10, 100, -100, 256, -256, 507, -507, 1024, -1024, 2047, -2047,
    2048, -2048, 4096, -4096, 8191, -8192, 16384, -16384, 30000, -30000, 32767, -32768, 12345,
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

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

/// Little-endian byte view of an `int16_t` block (the C harness hashes the
/// native-endian bytes; the oracle host is little-endian).
fn i16_bytes(blk: &[i16]) -> Vec<u8> {
    let mut v = Vec::with_capacity(blk.len() * 2);
    for &x in blk {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

/// Block patterns 0..=23 (mirrors `make_block` in the C harness).
fn make_block(blk: &mut [i16; 16], bp: i32, seed: u32) {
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
                *v = (i as i32 * 4096 - 32768) as i16;
            }
        }
        5..=20 => {
            blk.fill(0);
            blk[(bp - 5) as usize] = 30000;
        }
        21 => fill_i16(blk, seed),
        22 => fill_i16(blk, seed ^ 0x5555_AAAA),
        23 => {
            for (i, v) in blk.iter_mut().enumerate() {
                *v = if i & 1 != 0 { i16::MAX } else { i16::MIN };
            }
        }
        _ => unreachable!("block pattern {bp}"),
    }
}

/// Pixel fills 0..=4 (mirrors `make_pixels`).
fn make_pixels(p: &mut [u8], pf: i32, seed: u32) {
    match pf {
        0 => fill_u8(p, seed),
        1 => p.fill(0x00),
        2 => p.fill(0xFF),
        3 => p.fill(0x20),
        4 => {
            for (i, v) in p.iter_mut().enumerate() {
                *v = (i * 7) as u8;
            }
        }
        _ => unreachable!("pixel fill {pf}"),
    }
}

/// dst buffer: leading canary 0xA5, work region 3*stride+4, trailing 0x5A.
fn prep_dst(dst: &mut [u8; DST_SIZE], stride: i32, pf: i32, seed: u32) {
    dst[..DST_OFF].fill(0xA5);
    let work = 3 * stride as usize + 4;
    make_pixels(&mut dst[DST_OFF..DST_OFF + work], pf, seed);
    dst[DST_OFF + work..].fill(0x5A);
}

/// Mirrors the C harness's `Transcript` / `run_*` / `emit_digest`.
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

    fn emit(&mut self, kind: &str, label: &str, region: &[u8]) {
        let b0 = hex(&region[..8]);
        let last = hex(&region[region.len() - 8..]);
        writeln!(
            self.out,
            "{kind} {label} fnv={:016x} b0={b0} last={last}",
            fnv1a(region)
        )
        .unwrap();
    }

    fn run_idct_add(&mut self, stride: i32, bp: i32, pf: i32) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 16];
        let mut dst = [0u8; DST_SIZE];
        make_block(&mut blk, bp, 0x1234_5678 ^ c);
        prep_dst(&mut dst, stride, pf, 0x9ABC_DEF0 ^ c);
        rv34_idct_add_c(&mut dst[DST_OFF..], stride as isize, &mut blk);
        let label = format!(
            "c={} s={} bp={} pf={}",
            self.case_no, stride, bp, pf
        );
        self.emit("idct_add", &label, &dst);
        self.case_no += 1;
    }

    fn run_inv_transform_noround(&mut self, bp: i32) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 16];
        make_block(&mut blk, bp, 0x1234_5678 ^ c);
        rv34_inv_transform_noround_c(&mut blk);
        let label = format!("c={} bp={}", self.case_no, bp);
        self.emit("inv_transform_noround", &label, &i16_bytes(&blk));
        self.case_no += 1;
    }

    fn run_idct_dc_add(&mut self, stride: i32, dc: i32, pf: i32) {
        let c = self.case_no as u32;
        let mut dst = [0u8; DST_SIZE];
        prep_dst(&mut dst, stride, pf, 0x9ABC_DEF0 ^ c);
        rv34_idct_dc_add_c(&mut dst[DST_OFF..], stride as isize, dc);
        let label = format!(
            "c={} s={} dc={} pf={}",
            self.case_no, stride, dc, pf
        );
        self.emit("idct_dc_add", &label, &dst);
        self.case_no += 1;
    }

    fn run_inv_transform_dc_noround(&mut self, dc0: i16) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 16];
        fill_i16(&mut blk, 0x1234_5678 ^ c);
        blk[0] = dc0;
        rv34_inv_transform_dc_noround_c(&mut blk);
        let label = format!("c={} dc={}", self.case_no, dc0);
        self.emit(
            "inv_transform_dc_noround",
            &label,
            &i16_bytes(&blk),
        );
        self.case_no += 1;
    }

    /// Full 65536-value sweep of `block[0]`, aggregated into one digest.
    fn run_dc_noround_sweep(&mut self) {
        let mut h: u64 = 1_469_598_103_934_665_603;
        let mut first = [0u8; 8];
        let mut last = [0u8; 8];
        for v in 0..65536u32 {
            let mut blk = [0i16; 16];
            fill_i16(&mut blk, 0xDEAD_BEEF ^ v);
            blk[0] = v as u16 as i16;
            rv34_inv_transform_dc_noround_c(&mut blk);
            let bytes = i16_bytes(&blk);
            if v == 0 {
                first.copy_from_slice(&bytes[..8]);
            }
            for &b in &bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(1_099_511_628_211);
            }
            last.copy_from_slice(&bytes[24..]);
        }
        writeln!(
            self.out,
            "inv_transform_dc_noround c={} sweep=65536 fnv={:016x} b0={} last={}",
            self.case_no,
            h,
            hex(&first),
            hex(&last)
        )
        .unwrap();
        self.case_no += 1;
    }

    fn run_ctx_idct_add(&mut self, ctx: &Rv34DspContext, stride: i32, bp: i32, pf: i32) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 16];
        let mut dst = [0u8; DST_SIZE];
        make_block(&mut blk, bp, 0x1234_5678 ^ c);
        prep_dst(&mut dst, stride, pf, 0x9ABC_DEF0 ^ c);
        (ctx.rv34_idct_add)(&mut dst[DST_OFF..], stride as isize, &mut blk);
        let label = format!(
            "c={} s={} bp={} pf={}",
            self.case_no, stride, bp, pf
        );
        self.emit("ctx_idct_add", &label, &dst);
        self.case_no += 1;
    }

    fn run_ctx_inv_transform_noround(&mut self, ctx: &Rv34DspContext, bp: i32) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 16];
        make_block(&mut blk, bp, 0x1234_5678 ^ c);
        (ctx.rv34_inv_transform)(&mut blk);
        let label = format!("c={} bp={}", self.case_no, bp);
        self.emit(
            "ctx_inv_transform_noround",
            &label,
            &i16_bytes(&blk),
        );
        self.case_no += 1;
    }

    fn run_ctx_idct_dc_add(&mut self, ctx: &Rv34DspContext, stride: i32, dc: i32, pf: i32) {
        let c = self.case_no as u32;
        let mut dst = [0u8; DST_SIZE];
        prep_dst(&mut dst, stride, pf, 0x9ABC_DEF0 ^ c);
        (ctx.rv34_idct_dc_add)(&mut dst[DST_OFF..], stride as isize, dc);
        let label = format!(
            "c={} s={} dc={} pf={}",
            self.case_no, stride, dc, pf
        );
        self.emit("ctx_idct_dc_add", &label, &dst);
        self.case_no += 1;
    }

    fn run_ctx_inv_transform_dc_noround(&mut self, ctx: &Rv34DspContext, dc0: i16) {
        let c = self.case_no as u32;
        let mut blk = [0i16; 16];
        fill_i16(&mut blk, 0x1234_5678 ^ c);
        blk[0] = dc0;
        (ctx.rv34_inv_transform_dc)(&mut blk);
        let label = format!("c={} dc={}", self.case_no, dc0);
        self.emit(
            "ctx_inv_transform_dc_noround",
            &label,
            &i16_bytes(&blk),
        );
        self.case_no += 1;
    }
}

/// Context with dummy functions in the slots not owned by `rv34dsp.c`
/// (mirrors the C harness's `memset(&g_ctx, 0, ...)` + `ff_rv34dsp_init`).
fn dummy_context() -> Rv34DspContext {
    Rv34DspContext {
        put_pixels_tab: [[dummy_qpel; 16]; 2],
        avg_pixels_tab: [[dummy_qpel; 16]; 2],
        put_chroma_pixels_tab: [dummy_chroma; 2],
        avg_chroma_pixels_tab: [dummy_chroma; 2],
        rv40_weight_pixels_tab: [[dummy_weight; 2]; 2],
        rv34_inv_transform: dummy_inv_transform,
        rv34_inv_transform_dc: dummy_inv_transform,
        rv34_idct_add: dummy_idct_add,
        rv34_idct_dc_add: dummy_idct_dc_add,
        rv40_weak_loop_filter: [dummy_weak; 2],
        rv40_strong_loop_filter: [dummy_strong; 2],
        rv40_loop_filter_strength: [dummy_strength; 2],
    }
}

/// Case battery, in the exact order of the C harness's `run_all_cases`.
fn run_all_cases(t: &mut Transcript) {
    // 1. idct_add: stride x block-pattern sweep (pf=0).
    for &s in &STRIDES9 {
        for bp in 0..24 {
            t.run_idct_add(s, bp, 0);
        }
    }
    // 2. idct_add: stride x pixel-fill sweep (bp=21).
    for &s in &STRIDES9 {
        for pf in 0..5 {
            t.run_idct_add(s, 21, pf);
        }
    }
    // 3. idct_add: block-pattern x pixel-fill at stride 16.
    for bp in 0..24 {
        for pf in 0..5 {
            t.run_idct_add(16, bp, pf);
        }
    }
    // 4. idct_add: hash sweep.
    for i in 0..120u32 {
        let h1 = hash32(i * 6 + 1);
        let h2 = hash32(i * 6 + 2);
        let h3 = hash32(i * 6 + 3);
        t.run_idct_add(
            STRIDES14[(h1 % 14) as usize],
            (h2 % 24) as i32,
            (h3 % 5) as i32,
        );
    }

    // 5. inv_transform_noround: all block patterns.
    for bp in 0..24 {
        t.run_inv_transform_noround(bp);
    }
    // 6. inv_transform_noround: hash sweep.
    for i in 0..80u32 {
        let h1 = hash32(i * 6 + 1);
        t.run_inv_transform_noround((h1 % 24) as i32);
    }

    // 7. idct_dc_add: all dc at s=16 pf=0.
    for &dc in &DCS {
        t.run_idct_dc_add(16, dc, 0);
    }
    // 8. idct_dc_add: all dc at s=9 pf=3.
    for &dc in &DCS {
        t.run_idct_dc_add(9, dc, 3);
    }
    // 9. idct_dc_add: stride x pixel-fill at dc=100000.
    for &s in &STRIDES9 {
        for pf in 0..5 {
            t.run_idct_dc_add(s, 100_000, pf);
        }
    }
    // 10. idct_dc_add: hash sweep.
    for i in 0..120u32 {
        let h1 = hash32(i * 6 + 1);
        let h2 = hash32(i * 6 + 2);
        let h3 = hash32(i * 6 + 3);
        t.run_idct_dc_add(
            STRIDES14[(h1 % 14) as usize],
            DCS[(h2 % 21) as usize],
            (h3 % 5) as i32,
        );
    }

    // 11. inv_transform_dc_noround: edge values.
    for &v in &EDGE {
        t.run_inv_transform_dc_noround(v);
    }
    // 12. inv_transform_dc_noround: full 65536-value sweep.
    t.run_dc_noround_sweep();
    // 13. inv_transform_dc_noround: hash sweep.
    for i in 0..80u32 {
        let h1 = hash32(i * 6 + 1);
        t.run_inv_transform_dc_noround(h1 as u16 as i16);
    }

    // 14. context dispatch (through ff_rv34dsp_init pointers).
    let mut ctx = dummy_context();
    ff_rv34dsp_init(&mut ctx);
    t.run_ctx_idct_add(&ctx, 16, 21, 0);
    t.run_ctx_idct_add(&ctx, 9, 1, 2);
    t.run_ctx_inv_transform_noround(&ctx, 21);
    t.run_ctx_inv_transform_noround(&ctx, 0);
    t.run_ctx_idct_dc_add(&ctx, 16, 100_000, 3);
    t.run_ctx_idct_dc_add(&ctx, 5, -100_000, 0);
    t.run_ctx_inv_transform_dc_noround(&ctx, 32767);
    t.run_ctx_inv_transform_dc_noround(&ctx, -32768);
}

/// The 933-line digest transcript produced by the C harness.
const ORACLE_TRANSCRIPT: &str = r#"idct_add c=0 s=4 bp=0 pf=0 fnv=f20d06c60f986db3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=1 s=4 bp=1 pf=0 fnv=c4056f9a94ffff9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=2 s=4 bp=2 pf=0 fnv=bb8b008fbec90d7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=3 s=4 bp=3 pf=0 fnv=c6bf672bbe74e9fe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=4 s=4 bp=4 pf=0 fnv=2e599326d49f0b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=5 s=4 bp=5 pf=0 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=6 s=4 bp=6 pf=0 fnv=10a301709ff1aa83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=7 s=4 bp=7 pf=0 fnv=fc0b79de21212163 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=8 s=4 bp=8 pf=0 fnv=5cd89fc4e1cf364b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=9 s=4 bp=9 pf=0 fnv=e3ca50fa93664d23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=10 s=4 bp=10 pf=0 fnv=6009ca7deac409a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=11 s=4 bp=11 pf=0 fnv=248b2255a9548eeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=12 s=4 bp=12 pf=0 fnv=f0e57eb08276356b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=13 s=4 bp=13 pf=0 fnv=9346e613b9d817a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=14 s=4 bp=14 pf=0 fnv=f0a9cc502bac5da3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=15 s=4 bp=15 pf=0 fnv=fdde32e2bcb9976b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=16 s=4 bp=16 pf=0 fnv=86b476943216116b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=17 s=4 bp=17 pf=0 fnv=644297fcd6af7663 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=18 s=4 bp=18 pf=0 fnv=8df5ad195816d6a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=19 s=4 bp=19 pf=0 fnv=9af3686b72633d2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=20 s=4 bp=20 pf=0 fnv=82902cd5f12f0a6b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=21 s=4 bp=21 pf=0 fnv=ffbec3f455b0f409 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=22 s=4 bp=22 pf=0 fnv=dd1fe7a036e45d5f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=23 s=4 bp=23 pf=0 fnv=c82bc37148e01b5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=24 s=5 bp=0 pf=0 fnv=01f02ae0f45f40c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=25 s=5 bp=1 pf=0 fnv=b39422be4efc51b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=26 s=5 bp=2 pf=0 fnv=51c708363ce1aad7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=27 s=5 bp=3 pf=0 fnv=83cd1f9ca1ea14c5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=28 s=5 bp=4 pf=0 fnv=e0e39cb86ff17773 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=29 s=5 bp=5 pf=0 fnv=824dd6ce38f4f669 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=30 s=5 bp=6 pf=0 fnv=db2577247f82d893 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=31 s=5 bp=7 pf=0 fnv=5d9fcc7259a81b2d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=32 s=5 bp=8 pf=0 fnv=af5a6ebe9a13c66c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=33 s=5 bp=9 pf=0 fnv=31804b231019e2a7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=34 s=5 bp=10 pf=0 fnv=ba3dd4d72e37e70e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=35 s=5 bp=11 pf=0 fnv=92bbad3d7f8ecd17 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=36 s=5 bp=12 pf=0 fnv=2d88f37582a79f1a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=37 s=5 bp=13 pf=0 fnv=a271a701c29187bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=38 s=5 bp=14 pf=0 fnv=f8ec595161ae6fe3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=39 s=5 bp=15 pf=0 fnv=79cc40acc7f17f9d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=40 s=5 bp=16 pf=0 fnv=c64c5e5cd1aceacb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=41 s=5 bp=17 pf=0 fnv=a53e5cfcff3d6556 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=42 s=5 bp=18 pf=0 fnv=551ff0b16c211654 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=43 s=5 bp=19 pf=0 fnv=8fea0b319f16cd38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=44 s=5 bp=20 pf=0 fnv=3525d28c075bb405 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=45 s=5 bp=21 pf=0 fnv=740711beda58df6c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=46 s=5 bp=22 pf=0 fnv=991f2b0bc93f88cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=47 s=5 bp=23 pf=0 fnv=22b7b79d160e55aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=48 s=8 bp=0 pf=0 fnv=5ff64cfbe9516f66 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=49 s=8 bp=1 pf=0 fnv=5c5b9e984be7ae3c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=50 s=8 bp=2 pf=0 fnv=e8c56b359aef55b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=51 s=8 bp=3 pf=0 fnv=d052f23978c0b892 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=52 s=8 bp=4 pf=0 fnv=029968dbf16738bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=53 s=8 bp=5 pf=0 fnv=5e32ba57b7943a9a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=54 s=8 bp=6 pf=0 fnv=890f44c2b26ae537 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=55 s=8 bp=7 pf=0 fnv=5ca406423895c001 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=56 s=8 bp=8 pf=0 fnv=a68f717198f3a7d7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=57 s=8 bp=9 pf=0 fnv=7dd631cf3ddb2221 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=58 s=8 bp=10 pf=0 fnv=a53743be387f2a21 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=59 s=8 bp=11 pf=0 fnv=744694ca6e1642ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=60 s=8 bp=12 pf=0 fnv=fe635697cb53399d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=61 s=8 bp=13 pf=0 fnv=d7d0dd5aaa5a2dc5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=62 s=8 bp=14 pf=0 fnv=c23ad888b010bf80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=63 s=8 bp=15 pf=0 fnv=b25b7fe60eda1cbc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=64 s=8 bp=16 pf=0 fnv=4a08d0606c4ff930 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=65 s=8 bp=17 pf=0 fnv=f1823f9ed0e6079f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=66 s=8 bp=18 pf=0 fnv=e1b9ce48ad3ecf71 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=67 s=8 bp=19 pf=0 fnv=193a76c5b9fe6eda b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=68 s=8 bp=20 pf=0 fnv=af8e1a8f78452db1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=69 s=8 bp=21 pf=0 fnv=744e46e9cac05a70 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=70 s=8 bp=22 pf=0 fnv=694ffad94aabd114 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=71 s=8 bp=23 pf=0 fnv=a8fb301bda0bc62f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=72 s=9 bp=0 pf=0 fnv=addccbba0b4da368 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=73 s=9 bp=1 pf=0 fnv=fb79bb53a5eef6e6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=74 s=9 bp=2 pf=0 fnv=e246baec2e461eaa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=75 s=9 bp=3 pf=0 fnv=e2b6c2bd9e14cebe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=76 s=9 bp=4 pf=0 fnv=84966baa80456e90 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=77 s=9 bp=5 pf=0 fnv=9fdbc160a52dd458 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=78 s=9 bp=6 pf=0 fnv=aadf86eaf1e6e993 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=79 s=9 bp=7 pf=0 fnv=c8ccf66ad8f844f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=80 s=9 bp=8 pf=0 fnv=c2b538b76151407c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=81 s=9 bp=9 pf=0 fnv=94b98b8610c21148 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=82 s=9 bp=10 pf=0 fnv=ae21d967df4ae350 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=83 s=9 bp=11 pf=0 fnv=90e3bab446587a7e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=84 s=9 bp=12 pf=0 fnv=309118fcd402037f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=85 s=9 bp=13 pf=0 fnv=68a2930e1977fce3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=86 s=9 bp=14 pf=0 fnv=d3ad31614ee8e380 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=87 s=9 bp=15 pf=0 fnv=3f81e9514475491c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=88 s=9 bp=16 pf=0 fnv=0fbc341a4f918313 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=89 s=9 bp=17 pf=0 fnv=f06a24a2fdb347ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=90 s=9 bp=18 pf=0 fnv=6d31e1262afa223c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=91 s=9 bp=19 pf=0 fnv=67107b80b538dfc9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=92 s=9 bp=20 pf=0 fnv=f279f904b3e50e32 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=93 s=9 bp=21 pf=0 fnv=92fb2b56e706be5a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=94 s=9 bp=22 pf=0 fnv=06ceaaeb44926cbe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=95 s=9 bp=23 pf=0 fnv=764de6ec76d63016 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=96 s=16 bp=0 pf=0 fnv=3ddb3c1aa23fd2e4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=97 s=16 bp=1 pf=0 fnv=43a7c78ec4963c75 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=98 s=16 bp=2 pf=0 fnv=6e517daef7773b5e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=99 s=16 bp=3 pf=0 fnv=6d288e55a9aec801 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=100 s=16 bp=4 pf=0 fnv=2144f11606ce75ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=101 s=16 bp=5 pf=0 fnv=be64f9d006ddbf30 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=102 s=16 bp=6 pf=0 fnv=054448da0cb0a382 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=103 s=16 bp=7 pf=0 fnv=f61447854e68cb2e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=104 s=16 bp=8 pf=0 fnv=bfc8cc14c89365df b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=105 s=16 bp=9 pf=0 fnv=5f2deff6dd4e5519 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=106 s=16 bp=10 pf=0 fnv=85608a4fea23216b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=107 s=16 bp=11 pf=0 fnv=acafd5d49edd2881 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=108 s=16 bp=12 pf=0 fnv=b5a3f9052764412f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=109 s=16 bp=13 pf=0 fnv=357bf50c4c903dfa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=110 s=16 bp=14 pf=0 fnv=c9a7317397a7591b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=111 s=16 bp=15 pf=0 fnv=7ee13fdd81aa4c97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=112 s=16 bp=16 pf=0 fnv=3ffa5f6d7ff5cb44 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=113 s=16 bp=17 pf=0 fnv=aadc6e895e7eb87a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=114 s=16 bp=18 pf=0 fnv=8f715d05bc0c8362 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=115 s=16 bp=19 pf=0 fnv=d4a6db56a0d01a4b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=116 s=16 bp=20 pf=0 fnv=27cb5383726d1cb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=117 s=16 bp=21 pf=0 fnv=dec2fe1931d9b22c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=118 s=16 bp=22 pf=0 fnv=578a58d0cdaf91b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=119 s=16 bp=23 pf=0 fnv=f81fe079938f2044 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=120 s=17 bp=0 pf=0 fnv=6db81c29b0405ec5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=121 s=17 bp=1 pf=0 fnv=2a44e7fd212d2875 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=122 s=17 bp=2 pf=0 fnv=9ba9287dba4bac9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=123 s=17 bp=3 pf=0 fnv=a9522bad4086fc3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=124 s=17 bp=4 pf=0 fnv=500bffa79de9e32c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=125 s=17 bp=5 pf=0 fnv=d900a4c51e2b327d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=126 s=17 bp=6 pf=0 fnv=df581e1da05e7b18 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=127 s=17 bp=7 pf=0 fnv=f5842be9678ce8cc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=128 s=17 bp=8 pf=0 fnv=8bae4bf3f3a296a2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=129 s=17 bp=9 pf=0 fnv=fd349bd51fe2e7bc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=130 s=17 bp=10 pf=0 fnv=d295db5f3b2512ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=131 s=17 bp=11 pf=0 fnv=121c46ab181a3f99 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=132 s=17 bp=12 pf=0 fnv=b95dcccf790659f2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=133 s=17 bp=13 pf=0 fnv=ddb793c3d6ad96b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=134 s=17 bp=14 pf=0 fnv=14d6037f18bb0f5f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=135 s=17 bp=15 pf=0 fnv=fe1fe27244f5985e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=136 s=17 bp=16 pf=0 fnv=fd6fb1f2da50308d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=137 s=17 bp=17 pf=0 fnv=c0af0f6d39151655 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=138 s=17 bp=18 pf=0 fnv=ac5df74b91c8d5cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=139 s=17 bp=19 pf=0 fnv=b5c94173b8a54a91 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=140 s=17 bp=20 pf=0 fnv=d8068eda03812121 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=141 s=17 bp=21 pf=0 fnv=09d4fa9bf1a5b68d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=142 s=17 bp=22 pf=0 fnv=beab1d78d383e3e1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=143 s=17 bp=23 pf=0 fnv=6ea84d42f64c95b8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=144 s=32 bp=0 pf=0 fnv=35ceb7d58495fafb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=145 s=32 bp=1 pf=0 fnv=a21539da6dedea8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=146 s=32 bp=2 pf=0 fnv=9f93d1c86d3d7897 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=147 s=32 bp=3 pf=0 fnv=0b00901fbe05478a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=148 s=32 bp=4 pf=0 fnv=08f389bd8046f4e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=149 s=32 bp=5 pf=0 fnv=2bc2ee0ee216cd8c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=150 s=32 bp=6 pf=0 fnv=3976f2aa5d3e522a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=151 s=32 bp=7 pf=0 fnv=e72fdfb7f53422bf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=152 s=32 bp=8 pf=0 fnv=1c95698ae7c9dc7f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=153 s=32 bp=9 pf=0 fnv=2235a6a92b680686 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=154 s=32 bp=10 pf=0 fnv=f34e76694b05539e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=155 s=32 bp=11 pf=0 fnv=7a0a6b8073a3e769 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=156 s=32 bp=12 pf=0 fnv=e1e06db35c3e5a1c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=157 s=32 bp=13 pf=0 fnv=7092d616620bc1a4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=158 s=32 bp=14 pf=0 fnv=7c6092afb3248e15 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=159 s=32 bp=15 pf=0 fnv=a272c6d2c7ca1724 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=160 s=32 bp=16 pf=0 fnv=a18ee750c2e17e52 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=161 s=32 bp=17 pf=0 fnv=d4636b99e426c478 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=162 s=32 bp=18 pf=0 fnv=e9f0d011d31010f0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=163 s=32 bp=19 pf=0 fnv=ea13d2973202a960 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=164 s=32 bp=20 pf=0 fnv=bad4da0e4a6e41b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=165 s=32 bp=21 pf=0 fnv=c2245f4931c07091 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=166 s=32 bp=22 pf=0 fnv=9dfc60ece7a3f714 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=167 s=32 bp=23 pf=0 fnv=de4c4c0cdbe44539 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=168 s=33 bp=0 pf=0 fnv=b9b22a00b428d394 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=169 s=33 bp=1 pf=0 fnv=49eb49c52b8fe0f5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=170 s=33 bp=2 pf=0 fnv=b6603cebf63f78af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=171 s=33 bp=3 pf=0 fnv=8058a4e224d96011 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=172 s=33 bp=4 pf=0 fnv=ff60a5a3cf420a75 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=173 s=33 bp=5 pf=0 fnv=8df606fa1e04bc6f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=174 s=33 bp=6 pf=0 fnv=67e5feff86db09ce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=175 s=33 bp=7 pf=0 fnv=4b51bab161b1f8ac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=176 s=33 bp=8 pf=0 fnv=7d1f3e3174a4bc98 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=177 s=33 bp=9 pf=0 fnv=cb7ca5a90d52f15a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=178 s=33 bp=10 pf=0 fnv=6f55c4d72f38a1d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=179 s=33 bp=11 pf=0 fnv=9eb432e31d1d1602 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=180 s=33 bp=12 pf=0 fnv=270eaf5bbc8b28a7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=181 s=33 bp=13 pf=0 fnv=369f84729af22cc5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=182 s=33 bp=14 pf=0 fnv=70732f1d6a5e3bb4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=183 s=33 bp=15 pf=0 fnv=22cd88fe2e507ffe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=184 s=33 bp=16 pf=0 fnv=c4dc5826c0399596 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=185 s=33 bp=17 pf=0 fnv=738d264667f03e6e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=186 s=33 bp=18 pf=0 fnv=adac1fe7056e5bd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=187 s=33 bp=19 pf=0 fnv=e6a41326bd4b618c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=188 s=33 bp=20 pf=0 fnv=333a20af99c65a89 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=189 s=33 bp=21 pf=0 fnv=859a7501e507bda8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=190 s=33 bp=22 pf=0 fnv=2e1cc8e1c6b5c666 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=191 s=33 bp=23 pf=0 fnv=6e78200f9535c5ad b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=192 s=64 bp=0 pf=0 fnv=28daccd36ab88d69 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=193 s=64 bp=1 pf=0 fnv=ec0421fe1bb5cb11 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=194 s=64 bp=2 pf=0 fnv=0f2639820cdd9c35 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=195 s=64 bp=3 pf=0 fnv=4fdda141027d97bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=196 s=64 bp=4 pf=0 fnv=bee713c9b227ddf0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=197 s=64 bp=5 pf=0 fnv=200135000deaffae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=198 s=64 bp=6 pf=0 fnv=d2f08c9945729726 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=199 s=64 bp=7 pf=0 fnv=507694909bd4d515 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=200 s=64 bp=8 pf=0 fnv=b4d6ae89ea30b761 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=201 s=64 bp=9 pf=0 fnv=645abe00214041d0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=202 s=64 bp=10 pf=0 fnv=18d84f8b0a5b824b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=203 s=64 bp=11 pf=0 fnv=0e1c658532a19d5f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=204 s=64 bp=12 pf=0 fnv=976bcab8f613b3cd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=205 s=64 bp=13 pf=0 fnv=92ab070612e9f0d8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=206 s=64 bp=14 pf=0 fnv=6ad187a335c28f40 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=207 s=64 bp=15 pf=0 fnv=d3c146fe30b5524d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=208 s=64 bp=16 pf=0 fnv=839b713de2094c1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=209 s=64 bp=17 pf=0 fnv=8bc9a3bc1ab98719 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=210 s=64 bp=18 pf=0 fnv=5dcd2d4bfa4da53e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=211 s=64 bp=19 pf=0 fnv=eefaea98e88b65d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=212 s=64 bp=20 pf=0 fnv=f1695f880d9336b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=213 s=64 bp=21 pf=0 fnv=60d9014a3531d591 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=214 s=64 bp=22 pf=0 fnv=7413e60bb5a89ab5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=215 s=64 bp=23 pf=0 fnv=3937a7fa919e00d4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=216 s=4 bp=21 pf=0 fnv=35bc50a0b03342da b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=217 s=4 bp=21 pf=1 fnv=68f79d52a25c6edf b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=218 s=4 bp=21 pf=2 fnv=d95aa38a69b89f56 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=219 s=4 bp=21 pf=3 fnv=b0c97b4a45e77205 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=220 s=4 bp=21 pf=4 fnv=dafa0c849311c21d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=221 s=5 bp=21 pf=0 fnv=6de3219484a9a6aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=222 s=5 bp=21 pf=1 fnv=b308ffa3d7ce5718 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=223 s=5 bp=21 pf=2 fnv=6a5dec1a7796577a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=224 s=5 bp=21 pf=3 fnv=4c5dc5df7fb0ea90 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=225 s=5 bp=21 pf=4 fnv=99a30c19df03968a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=226 s=8 bp=21 pf=0 fnv=8822565f417440e0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=227 s=8 bp=21 pf=1 fnv=ef8c87abfbc19b2f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=228 s=8 bp=21 pf=2 fnv=6d5e2fd30215cd43 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=229 s=8 bp=21 pf=3 fnv=b206c1f39ffe02eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=230 s=8 bp=21 pf=4 fnv=e25ba29f7bff02fa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=231 s=9 bp=21 pf=0 fnv=eb4d4fbf94da250f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=232 s=9 bp=21 pf=1 fnv=b7412a15ec5aa960 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=233 s=9 bp=21 pf=2 fnv=861fd3a2f09fd068 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=234 s=9 bp=21 pf=3 fnv=f10045fa40b02db3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=235 s=9 bp=21 pf=4 fnv=bd5841a9feaddcc4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=236 s=16 bp=21 pf=0 fnv=35dce82327e96c31 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=237 s=16 bp=21 pf=1 fnv=c08f8203b0b7aec8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=238 s=16 bp=21 pf=2 fnv=5e6daf67e81ea388 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=239 s=16 bp=21 pf=3 fnv=9fe4c7fe5cbcea5e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=240 s=16 bp=21 pf=4 fnv=fcfe456c1ae6cded b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=241 s=17 bp=21 pf=0 fnv=b9d4f19b3002a212 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=242 s=17 bp=21 pf=1 fnv=22f7af77c8c4f8c5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=243 s=17 bp=21 pf=2 fnv=e48d8fcc79ca0742 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=244 s=17 bp=21 pf=3 fnv=84968047fc6c1c84 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=245 s=17 bp=21 pf=4 fnv=c68be60ef4c1db10 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=246 s=32 bp=21 pf=0 fnv=b72c8bb375d6f7cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=247 s=32 bp=21 pf=1 fnv=841a56f54929f522 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=248 s=32 bp=21 pf=2 fnv=8640ab889a5e14cd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=249 s=32 bp=21 pf=3 fnv=eb572745e564ba78 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=250 s=32 bp=21 pf=4 fnv=7e8561d34427ecf5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=251 s=33 bp=21 pf=0 fnv=d816a3cf66090f7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=252 s=33 bp=21 pf=1 fnv=a4fdee8dfbc14273 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=253 s=33 bp=21 pf=2 fnv=1d7c0857f5681c6c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=254 s=33 bp=21 pf=3 fnv=b5526cdc4d27a8e8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=255 s=33 bp=21 pf=4 fnv=76689c18fef9df93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=256 s=64 bp=21 pf=0 fnv=d96bc66a0e36cff6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=257 s=64 bp=21 pf=1 fnv=7fb179fd8644cf94 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=258 s=64 bp=21 pf=2 fnv=733f1dc4f9ce0405 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=259 s=64 bp=21 pf=3 fnv=37f3016492354c1b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=260 s=64 bp=21 pf=4 fnv=f8ede1ce96eb4422 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=261 s=16 bp=0 pf=0 fnv=3953f3ce9da782d6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=262 s=16 bp=0 pf=1 fnv=08bf0d7ef97e97bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=263 s=16 bp=0 pf=2 fnv=315f908c7fe2e347 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=264 s=16 bp=0 pf=3 fnv=61ffca7cb8ffdc7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=265 s=16 bp=0 pf=4 fnv=38ccd66c18160d93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=266 s=16 bp=1 pf=0 fnv=30a33071f191d54b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=267 s=16 bp=1 pf=1 fnv=c6f97253ce6b3bcb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=268 s=16 bp=1 pf=2 fnv=62ff4504ea71b9ce b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=269 s=16 bp=1 pf=3 fnv=962abb099786d80b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=270 s=16 bp=1 pf=4 fnv=bc657b2307f7831b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=271 s=16 bp=2 pf=0 fnv=6129369b6c1442d5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=272 s=16 bp=2 pf=1 fnv=0ae149b34ce0a31a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=273 s=16 bp=2 pf=2 fnv=a10dbb981eef7577 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=274 s=16 bp=2 pf=3 fnv=24d390876144dd7a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=275 s=16 bp=2 pf=4 fnv=911cfe4e5fdcebf9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=276 s=16 bp=3 pf=0 fnv=f30cdf93f4d3597a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=277 s=16 bp=3 pf=1 fnv=4790e87186005c01 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=278 s=16 bp=3 pf=2 fnv=315f908c7fe2e347 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=279 s=16 bp=3 pf=3 fnv=de96ea2ba703cdc1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=280 s=16 bp=3 pf=4 fnv=52477cba6532ed49 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=281 s=16 bp=4 pf=0 fnv=16391dfba4a94f9f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=282 s=16 bp=4 pf=1 fnv=fe35684f0d324613 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=283 s=16 bp=4 pf=2 fnv=cf97c0b5b964929f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=284 s=16 bp=4 pf=3 fnv=c994c027d9872893 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=285 s=16 bp=4 pf=4 fnv=3172e5a235346a7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=286 s=16 bp=5 pf=0 fnv=ed26f5680fab6457 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=287 s=16 bp=5 pf=1 fnv=6325fa393457aa2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=288 s=16 bp=5 pf=2 fnv=315f908c7fe2e347 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=289 s=16 bp=5 pf=3 fnv=8103521994da352b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=290 s=16 bp=5 pf=4 fnv=c808bd37b0bd1273 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=291 s=16 bp=6 pf=0 fnv=b632ba78e5c1a3bd b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=292 s=16 bp=6 pf=1 fnv=14d2148883975693 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=293 s=16 bp=6 pf=2 fnv=b8112e7ced35646f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=294 s=16 bp=6 pf=3 fnv=9f4e32bdb7e7a913 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=295 s=16 bp=6 pf=4 fnv=b483a546bae1f8cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=296 s=16 bp=7 pf=0 fnv=b76d6611d928001b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=297 s=16 bp=7 pf=1 fnv=b8f0f267d89e17f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=298 s=16 bp=7 pf=2 fnv=fd67c6699a86bc4f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=299 s=16 bp=7 pf=3 fnv=499e466e89882c73 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=300 s=16 bp=7 pf=4 fnv=1c7b56dad3ef166b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=301 s=16 bp=8 pf=0 fnv=7611295cb94556b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=302 s=16 bp=8 pf=1 fnv=f14fec928befa15b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=303 s=16 bp=8 pf=2 fnv=e83996560bcdfd77 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=304 s=16 bp=8 pf=3 fnv=27377fd436680f9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=305 s=16 bp=8 pf=4 fnv=2f74c360444b5853 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=306 s=16 bp=9 pf=0 fnv=afe28c970b38946a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=307 s=16 bp=9 pf=1 fnv=a7aa67a784305d33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=308 s=16 bp=9 pf=2 fnv=210343eb12f57f8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=309 s=16 bp=9 pf=3 fnv=aca1ab511cf7fcb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=310 s=16 bp=9 pf=4 fnv=a8aa28c3606ca803 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=311 s=16 bp=10 pf=0 fnv=8b25b5cc78c33529 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=312 s=16 bp=10 pf=1 fnv=a363920e830ce733 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=313 s=16 bp=10 pf=2 fnv=e03194bb90dca38f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=314 s=16 bp=10 pf=3 fnv=df95ae2030f64e33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=315 s=16 bp=10 pf=4 fnv=5bab5ed1cfb8936b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=316 s=16 bp=11 pf=0 fnv=baf569aec123ffbe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=317 s=16 bp=11 pf=1 fnv=7d6669a23c30517b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=318 s=16 bp=11 pf=2 fnv=36872f06c27a8397 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=319 s=16 bp=11 pf=3 fnv=ed329f1e2185767b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=320 s=16 bp=11 pf=4 fnv=ce60bd87e67ef9db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=321 s=16 bp=12 pf=0 fnv=fea87a2af5021017 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=322 s=16 bp=12 pf=1 fnv=5f187733468b4d7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=323 s=16 bp=12 pf=2 fnv=4ee188e2c283a797 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=324 s=16 bp=12 pf=3 fnv=136d697a577d6ebb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=325 s=16 bp=12 pf=4 fnv=aae2a24b35748333 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=326 s=16 bp=13 pf=0 fnv=99833806e420fd94 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=327 s=16 bp=13 pf=1 fnv=99af8538f235a933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=328 s=16 bp=13 pf=2 fnv=6c7597e6bfe54b8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=329 s=16 bp=13 pf=3 fnv=14ac2c848f1f3833 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=330 s=16 bp=13 pf=4 fnv=86d10c777d05d903 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=331 s=16 bp=14 pf=0 fnv=5fa19042f88c269c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=332 s=16 bp=14 pf=1 fnv=18e6a4085850cb33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=333 s=16 bp=14 pf=2 fnv=b3feaa407176f98f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=334 s=16 bp=14 pf=3 fnv=f168e9cf583db8f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=335 s=16 bp=14 pf=4 fnv=599a79df4851dbab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=336 s=16 bp=15 pf=0 fnv=ae32594f0279be36 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=337 s=16 bp=15 pf=1 fnv=01c0208722795d7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=338 s=16 bp=15 pf=2 fnv=e58dad4bcdd38197 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=339 s=16 bp=15 pf=3 fnv=09cb2dac70726bbb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=340 s=16 bp=15 pf=4 fnv=02ba021c688d62db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=341 s=16 bp=16 pf=0 fnv=3f89a38218c9eee8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=342 s=16 bp=16 pf=1 fnv=dd4078919ff4357b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=343 s=16 bp=16 pf=2 fnv=89734b588c9f6197 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=344 s=16 bp=16 pf=3 fnv=487d3c012d2e34bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=345 s=16 bp=16 pf=4 fnv=d59a4a67357965f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=346 s=16 bp=17 pf=0 fnv=1b85335b9adbf4a8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=347 s=16 bp=17 pf=1 fnv=b928375fe0127a33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=348 s=16 bp=17 pf=2 fnv=c10a30d6991cd48f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=349 s=16 bp=17 pf=3 fnv=2c9258da28b09573 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=350 s=16 bp=17 pf=4 fnv=71a30cd1400adf7b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=351 s=16 bp=18 pf=0 fnv=74bce84881019920 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=352 s=16 bp=18 pf=1 fnv=0f51f286bc1ae733 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=353 s=16 bp=18 pf=2 fnv=14bf7b96a0b1cd8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=354 s=16 bp=18 pf=3 fnv=6cf56bcd00135bf3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=355 s=16 bp=18 pf=4 fnv=66d6dc78367767eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=356 s=16 bp=19 pf=0 fnv=dbd3c9284a332947 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=357 s=16 bp=19 pf=1 fnv=e4842f34ebfe487b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=358 s=16 bp=19 pf=2 fnv=345d5cd7d758e097 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=359 s=16 bp=19 pf=3 fnv=5be2cc26fd44cf3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=360 s=16 bp=19 pf=4 fnv=cb4d875e29c86813 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=361 s=16 bp=20 pf=0 fnv=8351fd96df3f9bff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=362 s=16 bp=20 pf=1 fnv=730d29455d5b417b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=363 s=16 bp=20 pf=2 fnv=94afef5084e00b97 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=364 s=16 bp=20 pf=3 fnv=c51bb6f3e3fe6a3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=365 s=16 bp=20 pf=4 fnv=96d49cb1030394f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=366 s=16 bp=21 pf=0 fnv=7d6b315942e16a4a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=367 s=16 bp=21 pf=1 fnv=7581ecb0227a0843 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=368 s=16 bp=21 pf=2 fnv=7579c8049b253b5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=369 s=16 bp=21 pf=3 fnv=83b8d7d822ec83fc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=370 s=16 bp=21 pf=4 fnv=5f88a9d294caf8d2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=371 s=16 bp=22 pf=0 fnv=9a2cff797f7b9b02 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=372 s=16 bp=22 pf=1 fnv=476977c7feff79b4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=373 s=16 bp=22 pf=2 fnv=b76ce5eb21aee2ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=374 s=16 bp=22 pf=3 fnv=69911564f36ab85c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=375 s=16 bp=22 pf=4 fnv=a0fcad1ff77b026a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=376 s=16 bp=23 pf=0 fnv=ef24813857cafe91 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=377 s=16 bp=23 pf=1 fnv=449cf811d0a24acb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=378 s=16 bp=23 pf=2 fnv=e5951cee4ed79e20 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=379 s=16 bp=23 pf=3 fnv=5aeb4935c79e0e0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=380 s=16 bp=23 pf=4 fnv=b2763faf3b2ba0fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=381 s=33 bp=9 pf=3 fnv=de5af8190c172519 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=382 s=33 bp=10 pf=4 fnv=119b4d9d60ecd22a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=383 s=15 bp=14 pf=3 fnv=8b021ab8c2b3cd61 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=384 s=9 bp=12 pf=1 fnv=a201a3c8878b5369 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=385 s=64 bp=3 pf=4 fnv=6769242d434967c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=386 s=7 bp=10 pf=0 fnv=fb69cb35e2ffdcf9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=387 s=7 bp=20 pf=3 fnv=91360161d52f4311 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=388 s=16 bp=13 pf=1 fnv=99af8538f235a933 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=389 s=7 bp=3 pf=3 fnv=d95e4da0055d00eb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=390 s=6 bp=9 pf=1 fnv=2f7ae876faeaf63b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=391 s=4 bp=16 pf=3 fnv=86b476943216116b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=392 s=12 bp=10 pf=1 fnv=72ea18713a151383 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=393 s=5 bp=18 pf=1 fnv=7e3141a006b53289 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=394 s=12 bp=0 pf=0 fnv=f68d226b6fa6be83 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=395 s=15 bp=6 pf=4 fnv=6082650b5083ac55 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=396 s=64 bp=0 pf=1 fnv=f5591781a6ee96fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=397 s=15 bp=7 pf=1 fnv=4b1a88c26acf2681 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=398 s=5 bp=2 pf=2 fnv=aa077015b221c2ec b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=399 s=31 bp=17 pf=1 fnv=d14aef799ae24a99 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=400 s=15 bp=7 pf=1 fnv=4b1a88c26acf2681 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=401 s=64 bp=1 pf=0 fnv=3821e90af2f3e437 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=402 s=5 bp=3 pf=3 fnv=a94dc25368572d53 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=403 s=16 bp=14 pf=1 fnv=18e6a4085850cb33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=404 s=16 bp=13 pf=2 fnv=6c7597e6bfe54b8f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=405 s=9 bp=23 pf=1 fnv=fdce81528f98e955 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=406 s=16 bp=9 pf=3 fnv=aca1ab511cf7fcb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=407 s=31 bp=13 pf=2 fnv=9109931823473cd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=408 s=9 bp=16 pf=3 fnv=09146b568edcf209 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=409 s=9 bp=18 pf=0 fnv=9d6f59117f13ce8c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=410 s=17 bp=20 pf=1 fnv=f91418b717817d29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=411 s=32 bp=4 pf=3 fnv=a9a6b9fcf4ca58d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=412 s=7 bp=11 pf=0 fnv=b4ce710421cc6f38 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=413 s=8 bp=6 pf=1 fnv=57d0e18b9b788d33 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=414 s=16 bp=1 pf=1 fnv=c6f97253ce6b3bcb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=415 s=6 bp=7 pf=4 fnv=ae76bb1dfdf0751e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=416 s=4 bp=4 pf=0 fnv=2e599326d49f0b23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=417 s=8 bp=17 pf=3 fnv=02cb295512842293 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=418 s=32 bp=8 pf=0 fnv=5c1b2bddf12f4749 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=419 s=15 bp=23 pf=1 fnv=6fb709fba39b8b1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=420 s=5 bp=20 pf=3 fnv=5e400edfa31c2d79 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=421 s=4 bp=11 pf=0 fnv=248b2255a9548eeb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=422 s=8 bp=11 pf=3 fnv=df00cd11ba20f0db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=423 s=32 bp=12 pf=1 fnv=a4e6b8cb21b6a73b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=424 s=31 bp=20 pf=0 fnv=5604f6b8c01e4deb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=425 s=5 bp=17 pf=3 fnv=04680647e0f84d01 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=426 s=6 bp=16 pf=4 fnv=1a16f494a2ab7e0e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=427 s=9 bp=9 pf=2 fnv=d1f94f95b84bc2ac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=428 s=6 bp=19 pf=2 fnv=d1b552e424d6f395 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=429 s=15 bp=6 pf=2 fnv=58590ba30fc11246 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=430 s=17 bp=4 pf=4 fnv=af540211d792edaa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=431 s=33 bp=7 pf=1 fnv=64644ba84f6794b9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=432 s=8 bp=18 pf=1 fnv=e0d72785c767b2d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=433 s=15 bp=21 pf=3 fnv=4fcbf65ee0de2755 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=434 s=9 bp=18 pf=2 fnv=705ea97b08dadc8c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=435 s=33 bp=15 pf=2 fnv=4488c15a5c588bac b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=436 s=5 bp=14 pf=1 fnv=939723c07e63dee9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=437 s=17 bp=15 pf=0 fnv=ce485de5b5309173 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=438 s=64 bp=0 pf=1 fnv=f5591781a6ee96fb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=439 s=17 bp=23 pf=2 fnv=3af82e1e9334b385 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=440 s=9 bp=21 pf=3 fnv=e3d5088b562fdb15 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=441 s=5 bp=18 pf=3 fnv=628cdd3643d4ad69 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=442 s=33 bp=1 pf=3 fnv=cc51a21b1a493d5d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=443 s=9 bp=23 pf=4 fnv=3f38c484e89f8631 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=444 s=17 bp=5 pf=2 fnv=43ddad313cf16a4c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=445 s=32 bp=20 pf=2 fnv=bb5fac813c5704a7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=446 s=33 bp=16 pf=4 fnv=edec57d39b28b38e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=447 s=9 bp=10 pf=1 fnv=678388c1c1ab0659 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=448 s=5 bp=20 pf=1 fnv=da557adba8e38c19 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=449 s=32 bp=9 pf=0 fnv=24ba5d2943034bd0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=450 s=17 bp=12 pf=4 fnv=183b52a828ab228e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=451 s=9 bp=11 pf=4 fnv=47bb2923f97781aa b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=452 s=17 bp=7 pf=3 fnv=d428b2778c985659 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=453 s=6 bp=0 pf=4 fnv=103e585b0a5c7eee b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=454 s=7 bp=22 pf=2 fnv=994056017d361712 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=455 s=4 bp=23 pf=2 fnv=7368af01f49a9254 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=456 s=15 bp=11 pf=1 fnv=da7843245714f2f1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=457 s=16 bp=7 pf=1 fnv=b8f0f267d89e17f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=458 s=16 bp=11 pf=4 fnv=ce60bd87e67ef9db b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=459 s=7 bp=0 pf=4 fnv=403f9df0998ddce1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=460 s=9 bp=17 pf=4 fnv=ff618f8f165dc686 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=461 s=17 bp=1 pf=3 fnv=ed69c68b8f659f9d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=462 s=6 bp=18 pf=3 fnv=b1ff6dcd5f30ed3b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=463 s=12 bp=6 pf=2 fnv=3b83b5ad5041b1cb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=464 s=5 bp=15 pf=1 fnv=936d658330488699 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=465 s=16 bp=18 pf=1 fnv=0f51f286bc1ae733 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=466 s=64 bp=16 pf=2 fnv=b07fd009674ee5c7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=467 s=31 bp=22 pf=2 fnv=215b79f7b95e2229 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=468 s=8 bp=10 pf=1 fnv=b73fb1845f6ab0d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=469 s=16 bp=14 pf=3 fnv=f168e9cf583db8f3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=470 s=32 bp=1 pf=2 fnv=1e7cec0cb455a31e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=471 s=32 bp=1 pf=0 fnv=1c08c4aa4d3158f7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=472 s=5 bp=14 pf=3 fnv=a127e8855075bb89 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=473 s=15 bp=14 pf=2 fnv=de0e385abc082be6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=474 s=7 bp=5 pf=2 fnv=9a05c44839863cd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=475 s=7 bp=9 pf=2 fnv=81118ec393a0318e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=476 s=15 bp=3 pf=0 fnv=6fda97c2d66ce43e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=477 s=7 bp=2 pf=4 fnv=86175f9e715be1f5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=478 s=12 bp=11 pf=3 fnv=f5d2119760ed390b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=479 s=9 bp=5 pf=2 fnv=64b463b14be9cad4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=480 s=33 bp=4 pf=3 fnv=ae7aabd69a85ace9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=481 s=16 bp=21 pf=4 fnv=03134825a9b4e8f4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=482 s=12 bp=14 pf=0 fnv=c8391878d92f2fe1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=483 s=31 bp=18 pf=4 fnv=1bd9fb081bd96195 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=484 s=32 bp=8 pf=4 fnv=2b7a816c67029463 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=485 s=17 bp=22 pf=4 fnv=fe9a97c795e7c69c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=486 s=31 bp=23 pf=4 fnv=f72d2633363432ec b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=487 s=17 bp=20 pf=3 fnv=ae84626af35336c9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=488 s=9 bp=0 pf=3 fnv=72610ba28c7fd389 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=489 s=8 bp=9 pf=3 fnv=b50fe413dffada93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=490 s=6 bp=16 pf=4 fnv=1a16f494a2ab7e0e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=491 s=15 bp=7 pf=1 fnv=4b1a88c26acf2681 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=492 s=12 bp=15 pf=4 fnv=a54ba078ba6aa413 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=493 s=16 bp=11 pf=0 fnv=075d5a1450f8d545 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=494 s=6 bp=17 pf=3 fnv=b3b55e50ca14451b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=495 s=32 bp=14 pf=3 fnv=dbfa9556f5e5ebb3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=496 s=4 bp=3 pf=1 fnv=fa22dbe3b8aa0af1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=497 s=32 bp=4 pf=3 fnv=a9a6b9fcf4ca58d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=498 s=15 bp=12 pf=1 fnv=6276172106829d31 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=499 s=8 bp=18 pf=1 fnv=e0d72785c767b2d3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_add c=500 s=4 bp=18 pf=2 fnv=8df5ad195816d6a3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
inv_transform_noround c=501 bp=0 fnv=171bb79dc8e18503 b0=0000000000000000 last=0000000000000000
inv_transform_noround c=502 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=503 bp=2 fnv=2e35c1863e930fd0 b0=bcd440a2bf5dbf12 last=bf1240fcbf03bf00
inv_transform_noround c=504 bp=3 fnv=c81f0f267ecab750 b0=00000000ffff0300 last=00000000ffff0000
inv_transform_noround c=505 bp=4 fnv=e039a34ed311ddec b0=40a2b8cf58f330eb last=00b8b80bd8f170fc
inv_transform_noround c=506 bp=5 fnv=115f74cbcb98dea3 b0=021d021d021d021d last=021d021d021d021d
inv_transform_noround c=507 bp=6 fnv=6b8707a750f997c3 b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=508 bp=7 fnv=ae49b20cb2a2e4a3 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=509 bp=8 fnv=e68c5e3a5d4f8603 b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=510 bp=9 fnv=8c89b4d98c73355b b0=ef25ef25ef25ef25 last=10da10da10da10da
inv_transform_noround c=511 bp=10 fnv=829a5cea5e905133 b0=9c316d1492eb63ce last=63ce92eb6d149c31
inv_transform_noround c=512 bp=11 fnv=bffd1609cb93f833 b0=ef2510da10daef25 last=10daef25ef2510da
inv_transform_noround c=513 bp=12 fnv=b89a4985ab3bc383 b0=6d1463ce9c3192eb last=92eb9c3163ce6d14
inv_transform_noround c=514 bp=13 fnv=24810ff49b2d62c3 b0=021d021d021d021d last=021d021d021d021d
inv_transform_noround c=515 bp=14 fnv=e320ba3bfdddedeb b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=516 bp=15 fnv=50fe5a9def270743 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=517 bp=16 fnv=ea143a4ea04551bb b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=518 bp=17 fnv=5e90b07e56ec1d1b b0=9f0f9f0f9f0f9f0f last=60f060f060f060f0
inv_transform_noround c=519 bp=18 fnv=65efde40d65d36c3 b0=6d14690896f792eb last=92eb96f769086d14
inv_transform_noround c=520 bp=19 fnv=a6d5c0bd4061a563 b0=9f0f60f060f09f0f last=60f09f0f9f0f60f0
inv_transform_noround c=521 bp=20 fnv=16f576da5001aee3 b0=690892eb6d1496f7 last=96f76d1492eb6908
inv_transform_noround c=522 bp=21 fnv=1768dca2f2a34291 b0=821028e0311f78da last=fdd82a2b9801ebbe
inv_transform_noround c=523 bp=22 fnv=8862f74b7c789ce4 b0=070d54efac81cbc2 last=ca673d1ed53e4aba
inv_transform_noround c=524 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=525 bp=16 fnv=ea143a4ea04551bb b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=526 bp=6 fnv=6b8707a750f997c3 b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=527 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=528 bp=9 fnv=8c89b4d98c73355b b0=ef25ef25ef25ef25 last=10da10da10da10da
inv_transform_noround c=529 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=530 bp=13 fnv=24810ff49b2d62c3 b0=021d021d021d021d last=021d021d021d021d
inv_transform_noround c=531 bp=9 fnv=8c89b4d98c73355b b0=ef25ef25ef25ef25 last=10da10da10da10da
inv_transform_noround c=532 bp=16 fnv=ea143a4ea04551bb b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=533 bp=3 fnv=c81f0f267ecab750 b0=00000000ffff0300 last=00000000ffff0000
inv_transform_noround c=534 bp=18 fnv=65efde40d65d36c3 b0=6d14690896f792eb last=92eb96f769086d14
inv_transform_noround c=535 bp=0 fnv=171bb79dc8e18503 b0=0000000000000000 last=0000000000000000
inv_transform_noround c=536 bp=20 fnv=16f576da5001aee3 b0=690892eb6d1496f7 last=96f76d1492eb6908
inv_transform_noround c=537 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=538 bp=8 fnv=e68c5e3a5d4f8603 b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=539 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=540 bp=17 fnv=5e90b07e56ec1d1b b0=9f0f9f0f9f0f9f0f last=60f060f060f060f0
inv_transform_noround c=541 bp=19 fnv=a6d5c0bd4061a563 b0=9f0f60f060f09f0f last=60f09f0f9f0f60f0
inv_transform_noround c=542 bp=19 fnv=a6d5c0bd4061a563 b0=9f0f60f060f09f0f last=60f09f0f9f0f60f0
inv_transform_noround c=543 bp=20 fnv=16f576da5001aee3 b0=690892eb6d1496f7 last=96f76d1492eb6908
inv_transform_noround c=544 bp=15 fnv=50fe5a9def270743 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=545 bp=17 fnv=5e90b07e56ec1d1b b0=9f0f9f0f9f0f9f0f last=60f060f060f060f0
inv_transform_noround c=546 bp=15 fnv=50fe5a9def270743 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=547 bp=8 fnv=e68c5e3a5d4f8603 b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=548 bp=14 fnv=e320ba3bfdddedeb b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=549 bp=15 fnv=50fe5a9def270743 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=550 bp=14 fnv=e320ba3bfdddedeb b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=551 bp=10 fnv=829a5cea5e905133 b0=9c316d1492eb63ce last=63ce92eb6d149c31
inv_transform_noround c=552 bp=7 fnv=ae49b20cb2a2e4a3 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=553 bp=19 fnv=a6d5c0bd4061a563 b0=9f0f60f060f09f0f last=60f09f0f9f0f60f0
inv_transform_noround c=554 bp=15 fnv=50fe5a9def270743 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=555 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=556 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=557 bp=22 fnv=069bf4a1fb7f5028 b0=77bcd01a710fa4b1 last=3eddac0630428919
inv_transform_noround c=558 bp=8 fnv=e68c5e3a5d4f8603 b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=559 bp=16 fnv=ea143a4ea04551bb b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=560 bp=2 fnv=2e35c1863e930fd0 b0=bcd440a2bf5dbf12 last=bf1240fcbf03bf00
inv_transform_noround c=561 bp=12 fnv=b89a4985ab3bc383 b0=6d1463ce9c3192eb last=92eb9c3163ce6d14
inv_transform_noround c=562 bp=3 fnv=c81f0f267ecab750 b0=00000000ffff0300 last=00000000ffff0000
inv_transform_noround c=563 bp=3 fnv=c81f0f267ecab750 b0=00000000ffff0300 last=00000000ffff0000
inv_transform_noround c=564 bp=7 fnv=ae49b20cb2a2e4a3 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=565 bp=12 fnv=b89a4985ab3bc383 b0=6d1463ce9c3192eb last=92eb9c3163ce6d14
inv_transform_noround c=566 bp=14 fnv=e320ba3bfdddedeb b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=567 bp=9 fnv=8c89b4d98c73355b b0=ef25ef25ef25ef25 last=10da10da10da10da
inv_transform_noround c=568 bp=12 fnv=b89a4985ab3bc383 b0=6d1463ce9c3192eb last=92eb9c3163ce6d14
inv_transform_noround c=569 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=570 bp=14 fnv=e320ba3bfdddedeb b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=571 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=572 bp=2 fnv=2e35c1863e930fd0 b0=bcd440a2bf5dbf12 last=bf1240fcbf03bf00
inv_transform_noround c=573 bp=17 fnv=5e90b07e56ec1d1b b0=9f0f9f0f9f0f9f0f last=60f060f060f060f0
inv_transform_noround c=574 bp=11 fnv=bffd1609cb93f833 b0=ef2510da10daef25 last=10daef25ef2510da
inv_transform_noround c=575 bp=22 fnv=590e754744ad9e76 b0=810ecd740f8a8fe2 last=42af2ceee2d7707f
inv_transform_noround c=576 bp=6 fnv=6b8707a750f997c3 b0=ef259f0f60f010da last=ef259f0f60f010da
inv_transform_noround c=577 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=578 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=579 bp=4 fnv=e039a34ed311ddec b0=40a2b8cf58f330eb last=00b8b80bd8f170fc
inv_transform_noround c=580 bp=7 fnv=ae49b20cb2a2e4a3 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=581 bp=17 fnv=5e90b07e56ec1d1b b0=9f0f9f0f9f0f9f0f last=60f060f060f060f0
inv_transform_noround c=582 bp=19 fnv=a6d5c0bd4061a563 b0=9f0f60f060f09f0f last=60f09f0f9f0f60f0
inv_transform_noround c=583 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=584 bp=21 fnv=fa994a287bf32960 b0=ef107b08a64778b5 last=811834f259212f56
inv_transform_noround c=585 bp=11 fnv=bffd1609cb93f833 b0=ef2510da10daef25 last=10daef25ef2510da
inv_transform_noround c=586 bp=22 fnv=aa391ce09d9392c5 b0=c50a52197204544a last=dcdcae1645f9c567
inv_transform_noround c=587 bp=15 fnv=50fe5a9def270743 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=588 bp=21 fnv=9a5e2275c7cebf24 b0=f4f1660be7411966 last=b9cad0c755e74aeb
inv_transform_noround c=589 bp=7 fnv=ae49b20cb2a2e4a3 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=590 bp=10 fnv=829a5cea5e905133 b0=9c316d1492eb63ce last=63ce92eb6d149c31
inv_transform_noround c=591 bp=11 fnv=bffd1609cb93f833 b0=ef2510da10daef25 last=10daef25ef2510da
inv_transform_noround c=592 bp=19 fnv=a6d5c0bd4061a563 b0=9f0f60f060f09f0f last=60f09f0f9f0f60f0
inv_transform_noround c=593 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=594 bp=17 fnv=5e90b07e56ec1d1b b0=9f0f9f0f9f0f9f0f last=60f060f060f060f0
inv_transform_noround c=595 bp=23 fnv=f2433ee6e60b74b7 b0=3eed40a2bf5d412b last=3fff40fcbf0340ed
inv_transform_noround c=596 bp=11 fnv=bffd1609cb93f833 b0=ef2510da10daef25 last=10daef25ef2510da
inv_transform_noround c=597 bp=20 fnv=16f576da5001aee3 b0=690892eb6d1496f7 last=96f76d1492eb6908
inv_transform_noround c=598 bp=11 fnv=bffd1609cb93f833 b0=ef2510da10daef25 last=10daef25ef2510da
inv_transform_noround c=599 bp=18 fnv=65efde40d65d36c3 b0=6d14690896f792eb last=92eb96f769086d14
inv_transform_noround c=600 bp=7 fnv=ae49b20cb2a2e4a3 b0=021dfde2fde2021d last=021dfde2fde2021d
inv_transform_noround c=601 bp=22 fnv=359c5ca6e2959da4 b0=8583444800e649ea last=06de911782fa5ed7
inv_transform_noround c=602 bp=8 fnv=e68c5e3a5d4f8603 b0=9f0f10daef2560f0 last=9f0f10daef2560f0
inv_transform_noround c=603 bp=1 fnv=21005e4c5ac7cf2f b0=402bc05d40a240ed last=40edc00340fc40ff
inv_transform_noround c=604 bp=3 fnv=c81f0f267ecab750 b0=00000000ffff0300 last=00000000ffff0000
idct_dc_add c=605 s=16 dc=0 pf=0 fnv=4bc763214bd457b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=606 s=16 dc=1 pf=0 fnv=1f81f10ce2490c34 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=607 s=16 dc=-1 pf=0 fnv=cf577344ed854a67 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=608 s=16 dc=512 pf=0 fnv=22a8256d50c888ae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=609 s=16 dc=-512 pf=0 fnv=9413bc4cf1c46dbc b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=610 s=16 dc=4096 pf=0 fnv=2ab75fd249838aa2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=611 s=16 dc=-4096 pf=0 fnv=1877f4903fc17a44 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=612 s=16 dc=32767 pf=0 fnv=07539d1480ac6352 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=613 s=16 dc=-32768 pf=0 fnv=0ebdc75cc4fe8cf0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=614 s=16 dc=65535 pf=0 fnv=c49e6cb933da9dc9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=615 s=16 dc=-65536 pf=0 fnv=4c3f4d181374a84d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=616 s=16 dc=100000 pf=0 fnv=9e2ba2165c1aaee2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=617 s=16 dc=-100000 pf=0 fnv=4bb8604281e00265 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=618 s=16 dc=123456789 pf=0 fnv=908fad1cffce88ae b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=619 s=16 dc=-123456789 pf=0 fnv=cfc7dee24f20f099 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=620 s=16 dc=1048576 pf=0 fnv=cc1f6cc0887c37af b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=621 s=16 dc=-1048576 pf=0 fnv=ca9d407743a7cbb2 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=622 s=16 dc=197000 pf=0 fnv=fc36573efa144181 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=623 s=16 dc=-197000 pf=0 fnv=27bc102dcd38e50f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=624 s=16 dc=2147483647 pf=0 fnv=48b76ad7107147ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=625 s=16 dc=-2147483648 pf=0 fnv=47c9fc4bc208398f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=626 s=9 dc=0 pf=3 fnv=72610ba28c7fd389 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=627 s=9 dc=1 pf=3 fnv=72610ba28c7fd389 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=628 s=9 dc=-1 pf=3 fnv=72610ba28c7fd389 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=629 s=9 dc=512 pf=3 fnv=5c230fb6e612fce9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=630 s=9 dc=-512 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=631 s=9 dc=4096 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=632 s=9 dc=-4096 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=633 s=9 dc=32767 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=634 s=9 dc=-32768 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=635 s=9 dc=65535 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=636 s=9 dc=-65536 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=637 s=9 dc=100000 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=638 s=9 dc=-100000 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=639 s=9 dc=123456789 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=640 s=9 dc=-123456789 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=641 s=9 dc=1048576 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=642 s=9 dc=-1048576 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=643 s=9 dc=197000 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=644 s=9 dc=-197000 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=645 s=9 dc=2147483647 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=646 s=9 dc=-2147483648 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=647 s=4 dc=100000 pf=0 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=648 s=4 dc=100000 pf=1 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=649 s=4 dc=100000 pf=2 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=650 s=4 dc=100000 pf=3 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=651 s=4 dc=100000 pf=4 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=652 s=5 dc=100000 pf=0 fnv=684a14012eafb36f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=653 s=5 dc=100000 pf=1 fnv=94232b167fe11e99 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=654 s=5 dc=100000 pf=2 fnv=87e4005c5cea03c0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=655 s=5 dc=100000 pf=3 fnv=988b8f31f1c4a1f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=656 s=5 dc=100000 pf=4 fnv=4ddffaf1922d240a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=657 s=8 dc=100000 pf=0 fnv=8ecdea6b229a1a8e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=658 s=8 dc=100000 pf=1 fnv=d263d06399053fcb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=659 s=8 dc=100000 pf=2 fnv=1ba32eb48866fa3f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=660 s=8 dc=100000 pf=3 fnv=7c37ac032186f64b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=661 s=8 dc=100000 pf=4 fnv=e9ff38c78d1ed7ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=662 s=9 dc=100000 pf=0 fnv=b6046dbf46577c7f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=663 s=9 dc=100000 pf=1 fnv=9223b169adf58189 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=664 s=9 dc=100000 pf=2 fnv=64b463b14be9cad4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=665 s=9 dc=100000 pf=3 fnv=14dda19a5fba28e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=666 s=9 dc=100000 pf=4 fnv=554d328974bea9f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=667 s=16 dc=100000 pf=0 fnv=93bbec90e33e4c60 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=668 s=16 dc=100000 pf=1 fnv=6325fa393457aa2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=669 s=16 dc=100000 pf=2 fnv=315f908c7fe2e347 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=670 s=16 dc=100000 pf=3 fnv=8103521994da352b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=671 s=16 dc=100000 pf=4 fnv=c808bd37b0bd1273 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=672 s=17 dc=100000 pf=0 fnv=46a1dfa1d993eeab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=673 s=17 dc=100000 pf=1 fnv=566ec8e7d47a1f29 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=674 s=17 dc=100000 pf=2 fnv=43ddad313cf16a4c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=675 s=17 dc=100000 pf=3 fnv=5568cad4a2ba4449 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=676 s=17 dc=100000 pf=4 fnv=637ff03c687845c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=677 s=32 dc=100000 pf=0 fnv=722ee15618e6ec80 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=678 s=32 dc=100000 pf=1 fnv=dbbb8dae32064deb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=679 s=32 dc=100000 pf=2 fnv=9f09abba12868757 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=680 s=32 dc=100000 pf=3 fnv=809f936d14855ceb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=681 s=32 dc=100000 pf=4 fnv=91bd7762727a0e03 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=682 s=33 dc=100000 pf=0 fnv=4b19e2fe411770ff b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=683 s=33 dc=100000 pf=1 fnv=9ec1467b7ddd8ee9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=684 s=33 dc=100000 pf=2 fnv=717bf6958a1d367c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=685 s=33 dc=100000 pf=3 fnv=5be447a0b8d7c609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=686 s=33 dc=100000 pf=4 fnv=25ac97464b0cf926 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=687 s=64 dc=100000 pf=0 fnv=2b144190691c31b6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=688 s=64 dc=100000 pf=1 fnv=c3bc72c92a94796b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=689 s=64 dc=100000 pf=2 fnv=63ed9dd9ac902877 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=690 s=64 dc=100000 pf=3 fnv=f29ceff09b3d286b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=691 s=64 dc=100000 pf=4 fnv=7788735d2f326023 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=692 s=33 dc=-197000 pf=3 fnv=7557a82f905585a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=693 s=33 dc=32767 pf=4 fnv=25ac97464b0cf926 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=694 s=15 dc=197000 pf=3 fnv=462cfbe80cb78f31 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=695 s=9 dc=512 pf=1 fnv=24292f9cf3696609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=696 s=64 dc=1048576 pf=4 fnv=7788735d2f326023 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=697 s=7 dc=2147483647 pf=0 fnv=04dda0c5acc4bc23 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=698 s=7 dc=197000 pf=3 fnv=ba40d48b361e10d1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=699 s=16 dc=32767 pf=1 fnv=6325fa393457aa2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=700 s=7 dc=-4096 pf=3 fnv=e022dd059d0ff0b1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=701 s=6 dc=-4096 pf=1 fnv=9dc8e3e3ae8ef563 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=702 s=4 dc=-65536 pf=3 fnv=173a8735930398ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=703 s=12 dc=-65536 pf=1 fnv=a1fc45cc166d6e0b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=704 s=5 dc=-4096 pf=1 fnv=a035c9c930df3f79 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=705 s=12 dc=-4096 pf=0 fnv=be98c1b84935eed8 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=706 s=15 dc=-100000 pf=4 fnv=bc9df555fde05139 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=707 s=64 dc=65535 pf=1 fnv=c3bc72c92a94796b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=708 s=15 dc=32767 pf=1 fnv=a3261cd79532f591 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=709 s=5 dc=4096 pf=2 fnv=87e4005c5cea03c0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=710 s=31 dc=197000 pf=1 fnv=191f803de4ff8651 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=711 s=15 dc=-1048576 pf=1 fnv=cadd7efb184f0ab1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=712 s=64 dc=1 pf=0 fnv=b2a4bbf626a43772 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=713 s=5 dc=-197000 pf=3 fnv=73eca85ca6935059 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=714 s=16 dc=100000 pf=1 fnv=6325fa393457aa2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=715 s=16 dc=1 pf=2 fnv=315f908c7fe2e347 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=716 s=9 dc=197000 pf=1 fnv=9223b169adf58189 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=717 s=16 dc=65535 pf=3 fnv=8103521994da352b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=718 s=31 dc=-1048576 pf=2 fnv=39de54a3bffaa26e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=719 s=9 dc=1 pf=3 fnv=72610ba28c7fd389 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=720 s=9 dc=1048576 pf=0 fnv=6b11df5442558e7a b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=721 s=17 dc=-2147483648 pf=1 fnv=1e646d210bb42809 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=722 s=32 dc=2147483647 pf=3 fnv=a19a953b8bf4713b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=723 s=7 dc=-1 pf=0 fnv=3a8a3361bf15ec86 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=724 s=8 dc=1048576 pf=1 fnv=d263d06399053fcb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=725 s=16 dc=1 pf=1 fnv=08bf0d7ef97e97bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=726 s=6 dc=-512 pf=4 fnv=e40f6a9cb18f0ff6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=727 s=4 dc=32767 pf=0 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=728 s=8 dc=4096 pf=3 fnv=7c37ac032186f64b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=729 s=32 dc=-2147483648 pf=0 fnv=7aad619fdb801009 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=730 s=15 dc=4096 pf=1 fnv=a3261cd79532f591 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=731 s=5 dc=-2147483648 pf=3 fnv=73eca85ca6935059 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=732 s=4 dc=-2147483648 pf=0 fnv=173a8735930398ab b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=733 s=8 dc=-32768 pf=3 fnv=0da813ac522bd99b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=734 s=32 dc=0 pf=1 fnv=94fd8358df63117b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=735 s=31 dc=4096 pf=0 fnv=67bf650b2b2e3a1d b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=736 s=5 dc=-32768 pf=3 fnv=73eca85ca6935059 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=737 s=6 dc=-512 pf=4 fnv=e40f6a9cb18f0ff6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=738 s=9 dc=512 pf=2 fnv=64b463b14be9cad4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=739 s=6 dc=-65536 pf=2 fnv=d963b557f225a6b5 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=740 s=15 dc=512 pf=2 fnv=9bfe07ebd9a9ef8e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=741 s=17 dc=-65536 pf=4 fnv=bb4d1f6587b2c78e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=742 s=33 dc=-65536 pf=1 fnv=5c29b4ec21d44ec9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=743 s=8 dc=-4096 pf=1 fnv=c194ed4c30f7ec5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=744 s=15 dc=0 pf=3 fnv=a747a2f776e76691 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=745 s=9 dc=-4096 pf=2 fnv=1b0ceeb429c7a1c4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=746 s=33 dc=0 pf=2 fnv=717bf6958a1d367c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=747 s=5 dc=-32768 pf=1 fnv=a035c9c930df3f79 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=748 s=17 dc=65535 pf=0 fnv=ba47d798d8c0f40c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=749 s=64 dc=65535 pf=1 fnv=c3bc72c92a94796b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=750 s=17 dc=-2147483648 pf=2 fnv=d7517288298fc13c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=751 s=9 dc=-100000 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=752 s=5 dc=65535 pf=3 fnv=988b8f31f1c4a1f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=753 s=33 dc=-65536 pf=3 fnv=7557a82f905585a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=754 s=9 dc=4096 pf=4 fnv=554d328974bea9f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=755 s=17 dc=100000 pf=2 fnv=43ddad313cf16a4c b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=756 s=32 dc=-32768 pf=2 fnv=25f96d1a569061e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=757 s=33 dc=1 pf=4 fnv=1d20297de71c174e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=758 s=9 dc=32767 pf=1 fnv=9223b169adf58189 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=759 s=5 dc=197000 pf=1 fnv=94232b167fe11e99 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=760 s=32 dc=-100000 pf=0 fnv=412174885d467056 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=761 s=17 dc=512 pf=4 fnv=859a480a87ac725f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=762 s=9 dc=-2147483648 pf=4 fnv=94b97f600bdb029e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=763 s=17 dc=1 pf=3 fnv=f450e9618660ca69 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=764 s=6 dc=1048576 pf=4 fnv=65146382b7ea097e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=765 s=7 dc=-512 pf=2 fnv=af5da1b7a75bc816 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=766 s=4 dc=4096 pf=2 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=767 s=15 dc=197000 pf=1 fnv=a3261cd79532f591 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=768 s=16 dc=123456789 pf=1 fnv=08bf0d7ef97e97bb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=769 s=16 dc=-1 pf=4 fnv=38ccd66c18160d93 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=770 s=7 dc=-100000 pf=4 fnv=fb2436b70541ed59 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=771 s=9 dc=-123456789 pf=4 fnv=554d328974bea9f6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=772 s=17 dc=123456789 pf=3 fnv=c9111ee8fd5322e9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=773 s=6 dc=65535 pf=3 fnv=851ab250c1c67a13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=774 s=12 dc=-4096 pf=2 fnv=ed3501f0a4641673 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=775 s=5 dc=-197000 pf=1 fnv=a035c9c930df3f79 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=776 s=16 dc=1048576 pf=1 fnv=6325fa393457aa2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=777 s=64 dc=2147483647 pf=2 fnv=e70d4b542e926b07 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=778 s=31 dc=1 pf=2 fnv=5abebeca7f78ecbe b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=779 s=8 dc=123456789 pf=1 fnv=c194ed4c30f7ec5b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=780 s=16 dc=197000 pf=3 fnv=8103521994da352b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=781 s=32 dc=123456789 pf=2 fnv=25f96d1a569061e7 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=782 s=32 dc=2147483647 pf=0 fnv=1554da6993712620 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=783 s=5 dc=4096 pf=3 fnv=988b8f31f1c4a1f9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=784 s=15 dc=100000 pf=2 fnv=9bfe07ebd9a9ef8e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=785 s=7 dc=100000 pf=2 fnv=9a05c44839863cd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=786 s=7 dc=1048576 pf=2 fnv=9a05c44839863cd6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=787 s=15 dc=65535 pf=0 fnv=719af6f72bb58cfb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=788 s=7 dc=-32768 pf=4 fnv=fb2436b70541ed59 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=789 s=12 dc=-123456789 pf=3 fnv=748a213c0b09cafb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=790 s=9 dc=100000 pf=2 fnv=64b463b14be9cad4 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=791 s=33 dc=-65536 pf=3 fnv=7557a82f905585a9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=792 s=16 dc=-197000 pf=4 fnv=6312a869906eb153 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=793 s=12 dc=197000 pf=0 fnv=d380bfb185542b2b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=794 s=31 dc=0 pf=4 fnv=bb65466984dcbcb1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=795 s=32 dc=-32768 pf=4 fnv=693ad904bf5d7de3 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=796 s=17 dc=32767 pf=4 fnv=637ff03c687845c6 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=797 s=31 dc=197000 pf=4 fnv=0a4d1a63cf1b3cd9 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=798 s=17 dc=197000 pf=3 fnv=5568cad4a2ba4449 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=799 s=9 dc=-197000 pf=3 fnv=67cded31d0e38609 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=800 s=8 dc=-197000 pf=3 fnv=0da813ac522bd99b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=801 s=6 dc=-65536 pf=4 fnv=a88758c0dc809a9e b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=802 s=15 dc=32767 pf=1 fnv=a3261cd79532f591 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=803 s=12 dc=1048576 pf=4 fnv=181e24ad4a841043 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=804 s=16 dc=4096 pf=0 fnv=86774a8fbd352bde b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=805 s=6 dc=100000 pf=3 fnv=851ab250c1c67a13 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=806 s=32 dc=4096 pf=3 fnv=809f936d14855ceb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=807 s=4 dc=1048576 pf=1 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=808 s=32 dc=-65536 pf=3 fnv=a19a953b8bf4713b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=809 s=15 dc=512 pf=1 fnv=aa068b94a69a90d1 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=810 s=8 dc=512 pf=1 fnv=cf04ffb9e9767ccb b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
idct_dc_add c=811 s=4 dc=0 pf=2 fnv=ca63b27e8dff5d9b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
inv_transform_dc_noround c=812 dc=0 fnv=171bb79dc8e18503 b0=0000000000000000 last=0000000000000000
inv_transform_dc_noround c=813 dc=1 fnv=171bb79dc8e18503 b0=0000000000000000 last=0000000000000000
inv_transform_dc_noround c=814 dc=-1 fnv=ebf971b46638e0e3 b0=ffffffffffffffff last=ffffffffffffffff
inv_transform_dc_noround c=815 dc=2 fnv=171bb79dc8e18503 b0=0000000000000000 last=0000000000000000
inv_transform_dc_noround c=816 dc=-2 fnv=ebf971b46638e0e3 b0=ffffffffffffffff last=ffffffffffffffff
inv_transform_dc_noround c=817 dc=5 fnv=6d9044bfb3c653c3 b0=0100010001000100 last=0100010001000100
inv_transform_dc_noround c=818 dc=-5 fnv=ff0477e7adf3aba3 b0=fefffefffefffeff last=fefffefffefffeff
inv_transform_dc_noround c=819 dc=10 fnv=c404d1e19eab2283 b0=0200020002000200 last=0200020002000200
inv_transform_dc_noround c=820 dc=-10 fnv=16edb4a15d613843 b0=fdfffdfffdfffdff last=fdfffdfffdfffdff
inv_transform_dc_noround c=821 dc=100 fnv=e5c9e096beda9383 b0=1800180018001800 last=1800180018001800
inv_transform_dc_noround c=822 dc=-100 fnv=c25a5e47297aaee3 b0=e7ffe7ffe7ffe7ff last=e7ffe7ffe7ffe7ff
inv_transform_dc_noround c=823 dc=256 fnv=7ff547e1dff6a643 b0=3f003f003f003f00 last=3f003f003f003f00
inv_transform_dc_noround c=824 dc=-256 fnv=61dc8789a3412043 b0=c0ffc0ffc0ffc0ff last=c0ffc0ffc0ffc0ff
inv_transform_dc_noround c=825 dc=507 fnv=2f92af4352e779c3 b0=7d007d007d007d00 last=7d007d007d007d00
inv_transform_dc_noround c=826 dc=-507 fnv=97a4a5f9e15b9223 b0=82ff82ff82ff82ff last=82ff82ff82ff82ff
inv_transform_dc_noround c=827 dc=1024 fnv=bbe6920d401065c3 b0=fd00fd00fd00fd00 last=fd00fd00fd00fd00
inv_transform_dc_noround c=828 dc=-1024 fnv=66845e0e42a76023 b0=02ff02ff02ff02ff last=02ff02ff02ff02ff
inv_transform_dc_noround c=829 dc=2047 fnv=afe9d244a943d863 b0=fa01fa01fa01fa01 last=fa01fa01fa01fa01
inv_transform_dc_noround c=830 dc=-2047 fnv=30ac20ceef9120e3 b0=05fe05fe05fe05fe last=05fe05fe05fe05fe
inv_transform_dc_noround c=831 dc=2048 fnv=7c6880cdd74ee983 b0=fb01fb01fb01fb01 last=fb01fb01fb01fb01
inv_transform_dc_noround c=832 dc=-2048 fnv=30ac20ceef9120e3 b0=05fe05fe05fe05fe last=05fe05fe05fe05fe
inv_transform_dc_noround c=833 dc=4096 fnv=57c704aed0bd99e3 b0=f603f603f603f603 last=f603f603f603f603
inv_transform_dc_noround c=834 dc=-4096 fnv=cdd6960ba9d46d83 b0=0afc0afc0afc0afc last=0afc0afc0afc0afc
inv_transform_dc_noround c=835 dc=8191 fnv=f62048dafd1a6ba3 b0=eb07eb07eb07eb07 last=eb07eb07eb07eb07
inv_transform_dc_noround c=836 dc=-8192 fnv=c8eb320aed958003 b0=14f814f814f814f8 last=14f814f814f814f8
inv_transform_dc_noround c=837 dc=16384 fnv=0870202249193643 b0=d80fd80fd80fd80f last=d80fd80fd80fd80f
inv_transform_dc_noround c=838 dc=-16384 fnv=cceeafe3ed115783 b0=28f028f028f028f0 last=28f028f028f028f0
inv_transform_dc_noround c=839 dc=30000 fnv=115f74cbcb98dea3 b0=021d021d021d021d last=021d021d021d021d
inv_transform_dc_noround c=840 dc=-30000 fnv=51548b889614e0a3 b0=fde2fde2fde2fde2 last=fde2fde2fde2fde2
inv_transform_dc_noround c=841 dc=32767 fnv=c78da37c8ae48923 b0=af1faf1faf1faf1f last=af1faf1faf1faf1f
inv_transform_dc_noround c=842 dc=-32768 fnv=ea1de1ba211afa03 b0=50e050e050e050e0 last=50e050e050e050e0
inv_transform_dc_noround c=843 dc=12345 fnv=1172981cba45a243 b0=f00bf00bf00bf00b last=f00bf00bf00bf00b
inv_transform_dc_noround c=844 sweep=65536 fnv=dcf1e3dfe8a379a3 b0=0000000000000000 last=ffffffffffffffff
inv_transform_dc_noround c=845 dc=-28480 fnv=169efc5fbef7cb03 b0=75e475e475e475e4 last=75e475e475e475e4
inv_transform_dc_noround c=846 dc=-24090 fnv=9c221e78eae07703 b0=b4e8b4e8b4e8b4e8 last=b4e8b4e8b4e8b4e8
inv_transform_dc_noround c=847 dc=-12303 fnv=c686305d3ee84383 b0=1af41af41af41af4 last=1af41af41af41af4
inv_transform_dc_noround c=848 dc=12177 fnv=71e5743be66353e3 b0=c60bc60bc60bc60b last=c60bc60bc60bc60b
inv_transform_dc_noround c=849 dc=-26455 fnv=e0263dd98a204103 b0=6ae66ae66ae66ae6 last=6ae66ae66ae66ae6
inv_transform_dc_noround c=850 dc=13877 fnv=c3a900065706b803 b0=6b0d6b0d6b0d6b0d last=6b0d6b0d6b0d6b0d
inv_transform_dc_noround c=851 dc=27433 fnv=e835e3e946e1eba3 b0=871a871a871a871a last=871a871a871a871a
inv_transform_dc_noround c=852 dc=-152 fnv=61e98b204a58dca3 b0=daffdaffdaffdaff last=daffdaffdaffdaff
inv_transform_dc_noround c=853 dc=-2653 fnv=1296a27cbef42403 b0=6ffd6ffd6ffd6ffd last=6ffd6ffd6ffd6ffd
inv_transform_dc_noround c=854 dc=6018 fnv=e433f84a7d82a423 b0=d105d105d105d105 last=d105d105d105d105
inv_transform_dc_noround c=855 dc=-9688 fnv=5cf1f31c6b93d223 b0=a1f6a1f6a1f6a1f6 last=a1f6a1f6a1f6a1f6
inv_transform_dc_noround c=856 dc=11412 fnv=40a9cbb4994d2a43 b0=090b090b090b090b last=090b090b090b090b
inv_transform_dc_noround c=857 dc=-20977 fnv=d942be98ed2a48a3 b0=b6ebb6ebb6ebb6eb last=b6ebb6ebb6ebb6eb
inv_transform_dc_noround c=858 dc=-30680 fnv=8b2de029d15f7f83 b0=54e254e254e254e2 last=54e254e254e254e2
inv_transform_dc_noround c=859 dc=-17519 fnv=742bbbaf228468e3 b0=0fef0fef0fef0fef last=0fef0fef0fef0fef
inv_transform_dc_noround c=860 dc=-20583 fnv=2ed2e5e94a2b7883 b0=18ec18ec18ec18ec last=18ec18ec18ec18ec
inv_transform_dc_noround c=861 dc=-10237 fnv=4ac0e0e7710604e3 b0=19f619f619f619f6 last=19f619f619f619f6
inv_transform_dc_noround c=862 dc=3227 fnv=24a0038e5c9239e3 b0=1e031e031e031e03 last=1e031e031e031e03
inv_transform_dc_noround c=863 dc=10212 fnv=2dea77e9338f82c3 b0=e009e009e009e009 last=e009e009e009e009
inv_transform_dc_noround c=864 dc=-6913 fnv=bf3edaf11d061ec3 b0=50f950f950f950f9 last=50f950f950f950f9
inv_transform_dc_noround c=865 dc=-26743 fnv=4dc9bf2651ca7723 b0=23e623e623e623e6 last=23e623e623e623e6
inv_transform_dc_noround c=866 dc=-14241 fnv=26b82c48f6975283 b0=3af23af23af23af2 last=3af23af23af23af2
inv_transform_dc_noround c=867 dc=20432 fnv=25b430c3b9036663 b0=c213c213c213c213 last=c213c213c213c213
inv_transform_dc_noround c=868 dc=21814 fnv=25f721d5b55c1243 b0=1815181518151815 last=1815181518151815
inv_transform_dc_noround c=869 dc=28543 fnv=ea205bb7575639e3 b0=9a1b9a1b9a1b9a1b last=9a1b9a1b9a1b9a1b
inv_transform_dc_noround c=870 dc=28870 fnv=38ca90b250bb53a3 b0=eb1beb1beb1beb1b last=eb1beb1beb1beb1b
inv_transform_dc_noround c=871 dc=-3886 fnv=706941a9f41c3103 b0=3dfc3dfc3dfc3dfc last=3dfc3dfc3dfc3dfc
inv_transform_dc_noround c=872 dc=-13713 fnv=079e34673f8823a3 b0=bdf2bdf2bdf2bdf2 last=bdf2bdf2bdf2bdf2
inv_transform_dc_noround c=873 dc=18307 fnv=5b81b82ea9255543 b0=b411b411b411b411 last=b411b411b411b411
inv_transform_dc_noround c=874 dc=23167 fnv=4072f88fc47a1e63 b0=6716671667166716 last=6716671667166716
inv_transform_dc_noround c=875 dc=-14551 fnv=ce1c7a1748d98fe3 b0=edf1edf1edf1edf1 last=edf1edf1edf1edf1
inv_transform_dc_noround c=876 dc=29807 fnv=9683bd3cbc245783 b0=d21cd21cd21cd21c last=d21cd21cd21cd21c
inv_transform_dc_noround c=877 dc=24150 fnv=2303779074ba9b63 b0=5a175a175a175a17 last=5a175a175a175a17
inv_transform_dc_noround c=878 dc=-30504 fnv=76714145bf36d883 b0=80e280e280e280e2 last=80e280e280e280e2
inv_transform_dc_noround c=879 dc=-28944 fnv=b65d0615881b1183 b0=02e402e402e402e4 last=02e402e402e402e4
inv_transform_dc_noround c=880 dc=-18350 fnv=6a8362746bc3a463 b0=41ee41ee41ee41ee last=41ee41ee41ee41ee
inv_transform_dc_noround c=881 dc=8876 fnv=976eead302392bc3 b0=9508950895089508 last=9508950895089508
inv_transform_dc_noround c=882 dc=31579 fnv=0ba685c49463a7e3 b0=891e891e891e891e last=891e891e891e891e
inv_transform_dc_noround c=883 dc=1939 fnv=284513b89b0752c3 b0=e001e001e001e001 last=e001e001e001e001
inv_transform_dc_noround c=884 dc=-7385 fnv=5f815f1b16856dc3 b0=dbf8dbf8dbf8dbf8 last=dbf8dbf8dbf8dbf8
inv_transform_dc_noround c=885 dc=12820 fnv=6485688b36f57603 b0=650c650c650c650c last=650c650c650c650c
inv_transform_dc_noround c=886 dc=-28242 fnv=a6774276bfdb9303 b0=b0e4b0e4b0e4b0e4 last=b0e4b0e4b0e4b0e4
inv_transform_dc_noround c=887 dc=29049 fnv=5a636a49180da8c3 b0=171c171c171c171c last=171c171c171c171c
inv_transform_dc_noround c=888 dc=-32676 fnv=5dc598063ac82383 b0=66e066e066e066e0 last=66e066e066e066e0
inv_transform_dc_noround c=889 dc=-28201 fnv=f3d070379b763883 b0=bae4bae4bae4bae4 last=bae4bae4bae4bae4
inv_transform_dc_noround c=890 dc=27390 fnv=c2984fbccc637183 b0=7c1a7c1a7c1a7c1a last=7c1a7c1a7c1a7c1a
inv_transform_dc_noround c=891 dc=-10193 fnv=e310a6a33cbeda03 b0=24f624f624f624f6 last=24f624f624f624f6
inv_transform_dc_noround c=892 dc=-950 fnv=115d09165a902003 b0=14ff14ff14ff14ff last=14ff14ff14ff14ff
inv_transform_dc_noround c=893 dc=-3927 fnv=a040f10cd68631c3 b0=33fc33fc33fc33fc last=33fc33fc33fc33fc
inv_transform_dc_noround c=894 dc=-21829 fnv=b03cc14a23168b83 b0=e4eae4eae4eae4ea last=e4eae4eae4eae4ea
inv_transform_dc_noround c=895 dc=-23794 fnv=76eeddeaf6f47843 b0=fde8fde8fde8fde8 last=fde8fde8fde8fde8
inv_transform_dc_noround c=896 dc=-7882 fnv=02c0e1d81a373d83 b0=60f860f860f860f8 last=60f860f860f860f8
inv_transform_dc_noround c=897 dc=10583 fnv=922da1041c92b263 b0=3b0a3b0a3b0a3b0a last=3b0a3b0a3b0a3b0a
inv_transform_dc_noround c=898 dc=-15497 fnv=e8e1679221a5e383 b0=03f103f103f103f1 last=03f103f103f103f1
inv_transform_dc_noround c=899 dc=-188 fnv=022ad97b63bf3183 b0=d1ffd1ffd1ffd1ff last=d1ffd1ffd1ffd1ff
inv_transform_dc_noround c=900 dc=17343 fnv=a2b613c871ef9bc3 b0=c510c510c510c510 last=c510c510c510c510
inv_transform_dc_noround c=901 dc=-13343 fnv=42581407f2fb91c3 b0=18f318f318f318f3 last=18f318f318f318f3
inv_transform_dc_noround c=902 dc=2339 fnv=adf43820d6a56aa3 b0=4302430243024302 last=4302430243024302
inv_transform_dc_noround c=903 dc=-22857 fnv=db2dbb7b41165be3 b0=e5e9e5e9e5e9e5e9 last=e5e9e5e9e5e9e5e9
inv_transform_dc_noround c=904 dc=29997 fnv=115f74cbcb98dea3 b0=021d021d021d021d last=021d021d021d021d
inv_transform_dc_noround c=905 dc=24947 fnv=6ede4c6cf59fe643 b0=1f181f181f181f18 last=1f181f181f181f18
inv_transform_dc_noround c=906 dc=26326 fnv=2ba4251230b472e3 b0=7519751975197519 last=7519751975197519
inv_transform_dc_noround c=907 dc=26359 fnv=0d358e40b1c89be3 b0=7d197d197d197d19 last=7d197d197d197d19
inv_transform_dc_noround c=908 dc=10221 fnv=8b1b71acfab79e63 b0=e209e209e209e209 last=e209e209e209e209
inv_transform_dc_noround c=909 dc=30199 fnv=1ae2c165aa642ec3 b0=341d341d341d341d last=341d341d341d341d
inv_transform_dc_noround c=910 dc=-22078 fnv=5b90536e4fb57a03 b0=a6eaa6eaa6eaa6ea last=a6eaa6eaa6eaa6ea
inv_transform_dc_noround c=911 dc=-11301 fnv=158a171374102f63 b0=12f512f512f512f5 last=12f512f512f512f5
inv_transform_dc_noround c=912 dc=15603 fnv=6351855aa8c07fe3 b0=160f160f160f160f last=160f160f160f160f
inv_transform_dc_noround c=913 dc=-14327 fnv=84729fae336ea323 b0=25f225f225f225f2 last=25f225f225f225f2
inv_transform_dc_noround c=914 dc=-25271 fnv=38c539273b7705e3 b0=8fe78fe78fe78fe7 last=8fe78fe78fe78fe7
inv_transform_dc_noround c=915 dc=8359 fnv=0f0ba5341aa5f4c3 b0=1508150815081508 last=1508150815081508
inv_transform_dc_noround c=916 dc=-19893 fnv=21523faa16ab5743 b0=c3ecc3ecc3ecc3ec last=c3ecc3ecc3ecc3ec
inv_transform_dc_noround c=917 dc=-17436 fnv=d218ec2d41215f63 b0=23ef23ef23ef23ef last=23ef23ef23ef23ef
inv_transform_dc_noround c=918 dc=-19421 fnv=ae92afb80c12e843 b0=38ed38ed38ed38ed last=38ed38ed38ed38ed
inv_transform_dc_noround c=919 dc=-14150 fnv=759f726558a90ee3 b0=51f251f251f251f2 last=51f251f251f251f2
inv_transform_dc_noround c=920 dc=-17793 fnv=c24730d401e417e3 b0=cbeecbeecbeecbee last=cbeecbeecbeecbee
inv_transform_dc_noround c=921 dc=29286 fnv=3b55c3244f019783 b0=521c521c521c521c last=521c521c521c521c
inv_transform_dc_noround c=922 dc=-1872 fnv=35bcd36a55722103 b0=30fe30fe30fe30fe last=30fe30fe30fe30fe
inv_transform_dc_noround c=923 dc=12473 fnv=3ae2077f8faa2cc3 b0=0f0c0f0c0f0c0f0c last=0f0c0f0c0f0c0f0c
inv_transform_dc_noround c=924 dc=21819 fnv=2457324ae5a49523 b0=1915191519151915 last=1915191519151915
ctx_idct_add c=925 s=16 bp=21 pf=0 fnv=0500eca58fbe5a5f b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx_idct_add c=926 s=9 bp=1 pf=2 fnv=67ed835bc866641b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx_inv_transform_noround c=927 bp=21 fnv=b1a7a9453a6c7308 b0=8a44bba19a8616e9 last=02b40dfcb84dc458
ctx_inv_transform_noround c=928 bp=0 fnv=171bb79dc8e18503 b0=0000000000000000 last=0000000000000000
ctx_idct_dc_add c=929 s=16 dc=100000 pf=3 fnv=8103521994da352b b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx_idct_dc_add c=930 s=5 dc=-100000 pf=0 fnv=1a2108122ed1c1a0 b0=a5a5a5a5a5a5a5a5 last=5a5a5a5a5a5a5a5a
ctx_inv_transform_dc_noround c=931 dc=32767 fnv=c78da37c8ae48923 b0=af1faf1faf1faf1f last=af1faf1faf1faf1f
ctx_inv_transform_dc_noround c=932 dc=-32768 fnv=ea1de1ba211afa03 b0=50e050e050e050e0 last=50e050e050e050e0"#;

/// The 12 raw byte fixtures produced by the C harness (`harness raw`).
const RAW_FIXTURES: &str = r#"raw idct_add s=16 bp=21 pf=0 blk=77276a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c888 dst_in=a5a5a5a5a5a5a5a51ea2e48c086385441ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a dst_out=a5a5a5a5a5a5a5a500ff0022086385441ac128aee9aa1ebaff000000179fae4aca9f066765cc39c2ffff00005c675f4a66db2044973f168c0000ffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw idct_add s=9 bp=1 pf=2 blk=0080008000800080008000800080008000800080008000800080008000800080 dst_in=a5a5a5a5a5a5a5a5ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a dst_out=a5a5a5a5a5a5a5a500ff0000ffffffffffff00ffffffffffffff00ff0000ffffffffff00ff007f5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw idct_add s=5 bp=23 pf=4 blk=0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f dst_in=a5a5a5a5a5a5a5a500070e151c232a31383f464d545b626970777e5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a dst_out=a5a5a5a5a5a5a5a50000ff001cffff00ff3f0000ff00620000ff005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw inv_transform_noround bp=0 blk_in=0000000000000000000000000000000000000000000000000000000000000000 blk_out=0000000000000000000000000000000000000000000000000000000000000000
raw inv_transform_noround bp=21 blk_in=77276a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c888 blk_out=71f32211e1cd60ff621fcedc32dfa389ca642b148c9aefeb90ebd6e6f927a26b
raw inv_transform_noround bp=23 blk_in=0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f blk_out=3eed40a2bf5d412bc003bf1240edbf5d3ffc40edbf1240a23fff40fcbf0340ed
raw idct_dc_add s=16 dc=0 pf=0 dst_in=a5a5a5a5a5a5a5a51ea2e48c086385441ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a dst_out=a5a5a5a5a5a5a5a51ea2e48c086385441ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw idct_dc_add s=9 dc=100000 pf=3 dst_in=a5a5a5a5a5a5a5a5202020202020202020202020202020202020202020202020202020202020205a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a dst_out=a5a5a5a5a5a5a5a5ffffffff2020202020ffffffff2020202020ffffffff2020202020ffffffff5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw idct_dc_add s=5 dc=-2147483648 pf=1 dst_in=a5a5a5a5a5a5a5a5000000000000000000000000000000000000005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a dst_out=a5a5a5a5a5a5a5a5000000000000000000000000000000000000005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a
raw inv_transform_dc_noround dc=0 blk_in=00006a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c888 blk_out=0000000000000000000000000000000000000000000000000000000000000000
raw inv_transform_dc_noround dc=32767 blk_in=ff7f6a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c888 blk_out=af1faf1faf1faf1faf1faf1faf1faf1faf1faf1faf1faf1faf1faf1faf1faf1f
raw inv_transform_dc_noround dc=-32768 blk_in=00806a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c888 blk_out=50e050e050e050e050e050e050e050e050e050e050e050e050e050e050e050e0"#;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn unhex_i16(s: &str) -> [i16; 16] {
    let bytes = unhex(s);
    assert_eq!(bytes.len(), 32, "int16 block must be 32 bytes");
    let mut out = [0i16; 16];
    for (i, v) in out.iter_mut().enumerate() {
        *v = i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    }
    out
}

/// One parsed `raw <kind> <label> ...` line.
type RawCase = (String, HashMap<String, String>);

fn parse_raw_line(line: &str) -> RawCase {
    let mut it = line.split(' ');
    assert_eq!(it.next(), Some("raw"));
    let kind = it.next().expect("raw kind").to_string();
    let mut map = HashMap::new();
    for tok in it {
        let (k, v) = tok.split_once('=').expect("key=value");
        map.insert(k.to_string(), v.to_string());
    }
    (kind, map)
}

fn param(m: &HashMap<String, String>, key: &str) -> i32 {
    m.get(key)
        .unwrap_or_else(|| panic!("missing parameter {key}"))
        .parse()
        .unwrap()
}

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

/// The 933-case digest transcript must match the C harness byte for byte.
#[test]
fn rv34dsp_matches_c_oracle() {
    let mut t = Transcript::new();
    run_all_cases(&mut t);
    let want: Vec<&str> = ORACLE_TRANSCRIPT.lines().collect();
    let got: Vec<&str> = t.out.lines().collect();
    assert_eq!(want.len(), got.len(), "transcript line count");
    for (i, (w, g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(w, g, "transcript mismatch at line {i}");
    }
    assert_eq!(t.case_no, 933, "case count");
    assert_eq!(
        t.out.lines().filter(|l| l.starts_with("idct_add ")).count(),
        501,
        "idct_add case count"
    );
    assert_eq!(
        t.out
            .lines()
            .filter(|l| l.starts_with("inv_transform_noround "))
            .count(),
        104,
        "inv_transform_noround case count"
    );
    assert_eq!(
        t.out.lines().filter(|l| l.starts_with("idct_dc_add ")).count(),
        207,
        "idct_dc_add case count"
    );
    assert_eq!(
        t.out
            .lines()
            .filter(|l| l.starts_with("inv_transform_dc_noround "))
            .count(),
        113,
        "inv_transform_dc_noround case count"
    );
    assert_eq!(
        t.out.lines().filter(|l| l.starts_with("ctx_")).count(),
        8,
        "ctx case count"
    );
}

/// The 12 raw fixtures must match byte for byte (and the LCG mirror must
/// reproduce the embedded inputs).
#[test]
fn rv34dsp_raw_fixtures() {
    let mut checked = 0;
    for line in RAW_FIXTURES.lines().filter(|l| !l.trim().is_empty()) {
        let (kind, m) = parse_raw_line(line);
        match kind.as_str() {
            "idct_add" => {
                let s = param(&m, "s");
                let blk_in = unhex_i16(&m["blk"]);
                let dst_in = unhex(&m["dst_in"]);
                let dst_want = unhex(&m["dst_out"]);
                assert_eq!(dst_in.len(), DST_SIZE, "dst_in size");
                assert_eq!(dst_want.len(), DST_SIZE, "dst_out size");
                // Cross-check the LCG mirror against the embedded inputs.
                let mut blk_lcg = [0i16; 16];
                make_block(&mut blk_lcg, param(&m, "bp"), 0x1234_5678);
                assert_eq!(blk_lcg, blk_in, "block LCG mismatch");
                let mut dst_lcg = [0u8; DST_SIZE];
                prep_dst(&mut dst_lcg, s, param(&m, "pf"), 0x9ABC_DEF0);
                assert_eq!(dst_lcg, dst_in.as_slice(), "dst LCG mismatch");

                let mut blk = blk_in;
                let mut dst = dst_in;
                rv34_idct_add_c(&mut dst[DST_OFF..], s as isize, &mut blk);
                assert_eq!(dst, dst_want.as_slice(), "idct_add output mismatch");
                assert_eq!(blk, [0i16; 16], "block not zeroed");
            }
            "inv_transform_noround" => {
                let mut blk = unhex_i16(&m["blk_in"]);
                let want = unhex_i16(&m["blk_out"]);
                rv34_inv_transform_noround_c(&mut blk);
                assert_eq!(blk, want, "inv_transform_noround output mismatch");
            }
            "idct_dc_add" => {
                let s = param(&m, "s");
                let dc = param(&m, "dc");
                let dst_in = unhex(&m["dst_in"]);
                let dst_want = unhex(&m["dst_out"]);
                assert_eq!(dst_in.len(), DST_SIZE, "dst_in size");
                assert_eq!(dst_want.len(), DST_SIZE, "dst_out size");
                let mut dst_lcg = [0u8; DST_SIZE];
                prep_dst(&mut dst_lcg, s, param(&m, "pf"), 0x9ABC_DEF0);
                assert_eq!(dst_lcg, dst_in.as_slice(), "dst LCG mismatch");

                let mut dst = dst_in;
                rv34_idct_dc_add_c(&mut dst[DST_OFF..], s as isize, dc);
                assert_eq!(dst, dst_want.as_slice(), "idct_dc_add output mismatch");
            }
            "inv_transform_dc_noround" => {
                let mut blk = unhex_i16(&m["blk_in"]);
                let want = unhex_i16(&m["blk_out"]);
                rv34_inv_transform_dc_noround_c(&mut blk);
                assert_eq!(
                    blk, want,
                    "inv_transform_dc_noround output mismatch"
                );
            }
            other => panic!("unknown raw kind {other}"),
        }
        checked += 1;
    }
    assert_eq!(checked, 12, "expected 12 raw fixtures");
}

/// `ff_rv34dsp_init` must install the four C transform functions.
#[test]
fn rv34dsp_context_installs_c_paths() {
    let mut ctx = dummy_context();
    ff_rv34dsp_init(&mut ctx);
    let inv_transform: rustmpeg_codecs_video::rv34dsp::Rv34InvTransformFunc =
        rv34_inv_transform_noround_c;
    let inv_transform_dc: rustmpeg_codecs_video::rv34dsp::Rv34InvTransformFunc =
        rv34_inv_transform_dc_noround_c;
    let idct_add: rustmpeg_codecs_video::rv34dsp::Rv34IdctAddFunc = rv34_idct_add_c;
    let idct_dc_add: rustmpeg_codecs_video::rv34dsp::Rv34IdctDcAddFunc = rv34_idct_dc_add_c;
    assert!(std::ptr::fn_addr_eq(ctx.rv34_inv_transform, inv_transform));
    assert!(std::ptr::fn_addr_eq(
        ctx.rv34_inv_transform_dc,
        inv_transform_dc
    ));
    assert!(std::ptr::fn_addr_eq(ctx.rv34_idct_add, idct_add));
    assert!(std::ptr::fn_addr_eq(ctx.rv34_idct_dc_add, idct_dc_add));

    // Calling through the installed pointers must equal the direct kernels.
    let mut blk = [0i16; 16];
    fill_i16(&mut blk, 0x1234_5678);
    let mut a = blk;
    let mut b = blk;
    (ctx.rv34_inv_transform)(&mut a);
    rv34_inv_transform_noround_c(&mut b);
    assert_eq!(a, b);

    let mut d = [0u8; 64];
    let mut e = [0u8; 64];
    fill_u8(&mut d, 0x9ABC_DEF0);
    e.copy_from_slice(&d);
    let mut blk_a = blk;
    let mut blk_b = blk;
    (ctx.rv34_idct_add)(&mut d, 16, &mut blk_a);
    rv34_idct_add_c(&mut e, 16, &mut blk_b);
    assert_eq!(d, e);
    assert_eq!(blk_a, blk_b);
}

/// Edge cases: negative strides / short slices panic (C would be UB),
/// overlapping rows (stride < 4) are sequential, block zeroing.
#[test]
fn rv34dsp_edge_cases() {
    // Negative stride must panic (C would be UB).
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 64];
        let mut b = [0i16; 16];
        rv34_idct_add_c(&mut d, -16, &mut b);
    }));
    assert!(r.is_err(), "idct_add negative stride must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 64];
        rv34_idct_dc_add_c(&mut d, -16, 0);
    }));
    assert!(r.is_err(), "idct_dc_add negative stride must panic");

    // Short block must panic.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut b = [0i16; 8];
        rv34_inv_transform_noround_c(&mut b);
    }));
    assert!(r.is_err(), "short inv_transform_noround block must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut b = [0i16; 8];
        rv34_inv_transform_dc_noround_c(&mut b);
    }));
    assert!(r.is_err(), "short inv_transform_dc_noround block must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 64];
        let mut b = [0i16; 8];
        rv34_idct_add_c(&mut d, 16, &mut b);
    }));
    assert!(r.is_err(), "short idct_add block must panic");

    // Short dst must panic.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 8];
        let mut b = [0i16; 16];
        rv34_idct_add_c(&mut d, 16, &mut b);
    }));
    assert!(r.is_err(), "short idct_add dst must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 8];
        rv34_idct_dc_add_c(&mut d, 16, 0);
    }));
    assert!(r.is_err(), "short idct_dc_add dst must panic");

    // Overlapping rows (stride < 4): sequential read-modify-write, no panic,
    // canaries untouched, block zeroed.
    let mut d = [0xA5u8; 16];
    let mut b = [0i16; 16];
    b[0] = 100;
    rv34_idct_add_c(&mut d[4..12], 1, &mut b);
    assert_eq!(b, [0i16; 16], "block not zeroed");
    assert_eq!(&d[..4], &[0xA5u8; 4], "leading canary clobbered");
    assert_eq!(&d[12..], &[0xA5u8; 4], "trailing canary clobbered");

    // idct_dc_add with stride 1: the 4x4 block overlaps into 7 bytes and
    // the sequential read-modify-write order matters:
    //   i=0: 2 2 2 2 . . . .
    //   i=1: . 4 4 4 2 . . .
    //   i=2: . . 6 6 4 2 . .
    //   i=3: . . . 8 6 4 2 .
    let mut d = [0u8; 8];
    rv34_idct_dc_add_c(&mut d, 1, 10);
    assert_eq!(d, [2, 4, 6, 8, 6, 4, 2, 0]);
}

/// Real-FFmpeg oracle validation (see module docs for why a differential
/// comparison of the Rust port against the CLI is not possible here).
#[test]
fn system_ffmpeg_91_oracle() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    if !version.contains("9.1") {
        eprintln!("oracle ffmpeg is not 9.1; skipping external oracle validation");
        return;
    }

    // The rv30 / rv40 decoders are the only consumers of these kernels.
    let decoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&decoders.stdout);
    for name in ["rv30", "rv40"] {
        assert!(
            decoders
                .lines()
                .any(|l| l.split_whitespace().nth(1) == Some(name)),
            "{name} decoder missing from oracle ffmpeg:\n{decoders}"
        );
    }

    // `-cpuflags 0` forces the C paths; the flag must be accepted.
    let c = Command::new(&ffmpeg)
        .args(["-hide_banner", "-cpuflags", "0", "-decoders"])
        .output()
        .expect("ffmpeg -cpuflags 0 -decoders");
    assert!(
        c.status.success(),
        "ffmpeg -cpuflags 0 failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );

    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        if !pv.contains("9.1") {
            eprintln!("oracle ffprobe is not 9.1");
        }
    }

    // Functional smoke test: the oracle binary must actually process video
    // and the SIMD / `-cpuflags 0` paths must agree bit-exactly. RV30/RV40
    // have no native encoder, so no RV30/40 round trip is possible.
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_rv34dsp_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let m4v = dir.join("in.m4v");
    let raw = dir.join("ref.raw");
    let raw_c = dir.join("ref_c.raw");
    let enc = Command::new(&ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=5:duration=0.4",
            "-c:v",
            "mpeg4",
            "-qscale:v",
            "5",
            "-f",
            "m4v",
        ])
        .arg(&m4v)
        .output()
        .expect("ffmpeg encode");
    assert!(
        enc.status.success(),
        "encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    for (flag, out) in [(&[][..], &raw), (&["-cpuflags", "0"][..], &raw_c)] {
        let d = Command::new(&ffmpeg)
            .args(["-y", "-hide_banner", "-loglevel", "error"])
            .args(flag)
            .args(["-i"])
            .arg(&m4v)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(out)
            .output()
            .expect("ffmpeg decode");
        assert!(
            d.status.success(),
            "decode failed: {}",
            String::from_utf8_lossy(&d.stderr)
        );
    }
    let a = std::fs::read(&raw).unwrap();
    let b = std::fs::read(&raw_c).unwrap();
    assert_eq!(a, b, "SIMD vs -cpuflags 0 decode differ");
    assert!(
        !a.is_empty() && a.len() % (64 * 48 * 3 / 2) == 0,
        "unexpected raw size {}",
        a.len()
    );
    eprintln!("smoke test: {} bytes, SIMD path == C path", a.len());

    let _ = std::fs::remove_dir_all(&dir);
}

fn dummy_qpel(_: &mut [u8], _: &[u8], _: isize) {}
fn dummy_chroma(_: &mut [u8], _: &[u8], _: isize, _: i32, _: i32, _: i32) {}
fn dummy_weight(_: &mut [u8], _: &[u8], _: &[u8], _: i32, _: i32, _: isize) {}
fn dummy_inv_transform(_: &mut [i16]) {}
fn dummy_idct_add(_: &mut [u8], _: isize, _: &mut [i16]) {}
fn dummy_idct_dc_add(_: &mut [u8], _: isize, _: i32) {}
fn dummy_weak(
    _: &mut [u8],
    _: isize,
    _: i32,
    _: i32,
    _: i32,
    _: i32,
    _: i32,
    _: i32,
    _: i32,
) {
}
fn dummy_strong(_: &mut [u8], _: isize, _: i32, _: i32, _: i32, _: i32) {}
fn dummy_strength(
    _: &mut [u8],
    _: isize,
    _: i32,
    _: i32,
    _: i32,
    _: &mut i32,
    _: &mut i32,
) -> i32 {
    0
}
