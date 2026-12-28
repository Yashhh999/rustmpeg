//! Oracle differential for [`rustmpeg_filter::colorspacedsp`] — the scalar C
//! colour-space DSP kernels of `libavfilter/colorspacedsp.c` +
//! `colorspacedsp_template.c` + `colorspacedsp_yuv2yuv_template.c`
//! (FFmpeg release/9.1, commit `08fe207`).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/oracle_filter_colorspacedsp.hex` was produced
//! by compiling the **verbatim** upstream sources with `gcc -O2 -fwrapv`
//! against the configured FFmpeg 9.1 source tree (`/home/vscode/ffmpeg9`,
//! `ARCH_X86=0` / `HAVE_X86ASM=0`, so only the scalar C paths are
//! exercised) and linking the static libavutil from
//! `/home/vscode/ffmpeg9-inst`.  The harness
//! (`tests/oracle_filter_colorspacedsp/harness.c`) drives every kernel —
//! all 9 `yuv2rgb_*_c`, 9 `rgb2yuv_*_c`, 9 `rgb2yuv_fsb_*_c`, 27
//! `yuv2yuv_*_c` and `multiply3x3_c` — through the `ColorSpaceDSPContext`
//! dispatch tables filled by `ff_colorspacedsp_init`, over deterministic
//! xorshift32-filled planes (2 elements / 2 rows of padding beyond what the
//! kernels can touch; the full allocations are dumped) at 12 sizes from
//! 0x0 to 33x32, three coefficient modes (small fixed matrix, mixed matrix
//! with negatives, fully random `int16` to stress the `-fwrapv` wrapping
//! paths) and all chroma-subsampling parities.  The `rgb2yuv_fsb` scratch
//! bases are zero-initialised exactly like `vf_colorspace.c`'s
//! `dither_scratch_base` (`w + 4` / `AV_CEIL_RSHIFT(w, SS_W) + 4` ints,
//! passed with a one-element left pad).  The same harness was rebuilt with
//! `-fsanitize=undefined,address` (clean, byte-identical output).
//!
//! # Wire format
//!
//! The fixture is the hex of the harness' stdout; each case is a block of
//! named lines terminated by `END`:
//!
//! ```text
//! CASE <kind> <idx>            kind = yuv2rgb|rgb2yuv|fsb|yuv2yuv|mul3x3
//! w <int> h <int> bpp <int> ss <int> bpp2 <int>
//! ys0 <int> ys1 <int> ys2 <int> rs <int>
//! ds0 <int> ds1 <int> ds2 <int>
//! p0len <int> p1len <int> p2len <int>
//! q0len <int> q1len <int> q2len <int>
//! sclen <int>
//! coeffs <hex 144>             3x3x8 int16 matrix
//! offs <hex 16|32>             yuv_offset[8] or yuv_offset[2][8]
//! p0 <hex> p1 <hex> p2 <hex>   input planes (full allocations)
//! q0 <hex> q1 <hex> q2 <hex>   expected output planes (full allocations)
//! scratch <hex>                fsb only: six rnd_scratch base allocations
//! END
//! ```
//!
//! Strides are in bytes except `rs` (rgb stride, in `int16` elements),
//! exactly as `vf_colorspace.c` passes them.  For `yuv2yuv`, `ys*` are the
//! source strides and `ds*` the destination strides; `bpp`/`bpp2` are the
//! input/output bit-depth indices.  This test replays each case through the
//! Rust port (dispatched through the context tables, which also verifies
//! `ff_colorspacedsp_init`) and requires byte-exact equality of the full
//! output allocations — including the padding, which must stay untouched —
//! and, for `fsb`, of the final scratch state.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

use rustmpeg_filter::colorspacedsp::{
    ff_colorspacedsp_init, ColorSpaceDSPContext, BPP_8, BPP_10, BPP_12,
    SS_444, SS_422, SS_420,
    multiply3x3_c,
    rgb2yuv_444p8_c, rgb2yuv_422p8_c, rgb2yuv_420p8_c,
    rgb2yuv_444p10_c, rgb2yuv_422p10_c, rgb2yuv_420p10_c,
    rgb2yuv_444p12_c, rgb2yuv_422p12_c, rgb2yuv_420p12_c,
    rgb2yuv_fsb_444p8_c, rgb2yuv_fsb_422p8_c, rgb2yuv_fsb_420p8_c,
    rgb2yuv_fsb_444p10_c, rgb2yuv_fsb_422p10_c, rgb2yuv_fsb_420p10_c,
    rgb2yuv_fsb_444p12_c, rgb2yuv_fsb_422p12_c, rgb2yuv_fsb_420p12_c,
    yuv2rgb_444p8_c, yuv2rgb_422p8_c, yuv2rgb_420p8_c,
    yuv2rgb_444p10_c, yuv2rgb_422p10_c, yuv2rgb_420p10_c,
    yuv2rgb_444p12_c, yuv2rgb_422p12_c, yuv2rgb_420p12_c,
    yuv2yuv_444p8to8_c, yuv2yuv_422p8to8_c, yuv2yuv_420p8to8_c,
    yuv2yuv_444p8to10_c, yuv2yuv_422p8to10_c, yuv2yuv_420p8to10_c,
    yuv2yuv_444p8to12_c, yuv2yuv_422p8to12_c, yuv2yuv_420p8to12_c,
    yuv2yuv_444p10to8_c, yuv2yuv_422p10to8_c, yuv2yuv_420p10to8_c,
    yuv2yuv_444p10to10_c, yuv2yuv_422p10to10_c, yuv2yuv_420p10to10_c,
    yuv2yuv_444p10to12_c, yuv2yuv_422p10to12_c, yuv2yuv_420p10to12_c,
    yuv2yuv_444p12to8_c, yuv2yuv_422p12to8_c, yuv2yuv_420p12to8_c,
    yuv2yuv_444p12to10_c, yuv2yuv_422p12to10_c, yuv2yuv_420p12to10_c,
    yuv2yuv_444p12to12_c, yuv2yuv_422p12to12_c, yuv2yuv_420p12to12_c,
};

const FIXTURE: &str = include_str!("fixtures/oracle_filter_colorspacedsp.hex");

// ------------------------------------------------------------------ hex IO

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

// --------------------------------------------------------------- small helpers

fn bytes_to_i16(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2)
        .map(|c| i16::from_ne_bytes([c[0], c[1]]))
        .collect()
}

fn i16_to_bytes(v: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_ne_bytes());
    }
    out
}

fn parse_coeffs(b: &[u8]) -> [[[i16; 8]; 3]; 3] {
    let mut c = [[[0i16; 8]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..8 {
                let o = ((i * 3 + j) * 8 + k) * 2;
                c[i][j][k] = i16::from_ne_bytes([b[o], b[o + 1]]);
            }
        }
    }
    c
}

fn parse_off8(b: &[u8]) -> [i16; 8] {
    let mut o = [0i16; 8];
    for k in 0..8 {
        o[k] = i16::from_ne_bytes([b[2 * k], b[2 * k + 1]]);
    }
    o
}

fn parse_off16(b: &[u8]) -> [[i16; 8]; 2] {
    [parse_off8(&b[..16]), parse_off8(&b[16..])]
}

fn ceil_rshift(a: usize, sh: u32) -> usize {
    if sh == 0 {
        a
    } else {
        (a + (1usize << sh) - 1) >> sh
    }
}

fn ss_w_of(ss: usize) -> u32 {
    if ss == SS_444 {
        0
    } else {
        1
    }
}

// ------------------------------------------------------------------- fixture

#[derive(Debug)]
struct Case {
    kind: String,
    idx: usize,
    w: usize,
    h: usize,
    bpp: usize,
    ss: usize,
    bpp2: usize,
    ys: [usize; 3],
    rs: usize,
    ds: [usize; 3],
    p: [Vec<u8>; 3],
    q: [Vec<u8>; 3],
    coeffs: Vec<u8>,
    offs: Vec<u8>,
    scratch: Vec<u8>,
}

fn parse(text: &str) -> Vec<Case> {
    let mut out = Vec::new();
    for block in text.split("\nEND\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let mut kind = String::new();
        let mut idx = 0usize;
        let mut w = 0usize;
        let mut h = 0usize;
        let mut bpp = 0usize;
        let mut ss = 0usize;
        let mut bpp2 = 0usize;
        let mut ys = [0usize; 3];
        let mut rs = 0usize;
        let mut ds = [0usize; 3];
        let mut plen = [0usize; 3];
        let mut qlen = [0usize; 3];
        let mut sclen = 0usize;
        let mut coeffs = Vec::new();
        let mut offs = Vec::new();
        let mut p = [Vec::new(), Vec::new(), Vec::new()];
        let mut q = [Vec::new(), Vec::new(), Vec::new()];
        let mut scratch = Vec::new();
        for line in block.lines() {
            let line = line.trim_end();
            if let Some(rest) = line.strip_prefix("CASE ") {
                let mut it = rest.split_whitespace();
                kind = it.next().unwrap().to_string();
                idx = it.next().unwrap().parse().unwrap();
            } else if let Some(rest) = line.strip_prefix("w ") {
                // "w <int> h <int> bpp <int> ss <int> bpp2 <int>"
                let v: Vec<usize> = rest
                    .split_whitespace()
                    .step_by(2)
                    .map(|x| x.parse().unwrap())
                    .collect();
                w = v[0];
                h = v[1];
                bpp = v[2];
                ss = v[3];
                bpp2 = v[4];
            } else if let Some(rest) = line.strip_prefix("ys0 ") {
                // "ys0 <int> ys1 <int> ys2 <int> rs <int>"
                let v: Vec<usize> = rest
                    .split_whitespace()
                    .step_by(2)
                    .map(|x| x.parse().unwrap())
                    .collect();
                ys = [v[0], v[1], v[2]];
                rs = v[3];
            } else if let Some(rest) = line.strip_prefix("ds0 ") {
                let v: Vec<usize> = rest
                    .split_whitespace()
                    .step_by(2)
                    .map(|x| x.parse().unwrap())
                    .collect();
                ds = [v[0], v[1], v[2]];
            } else if let Some(rest) = line.strip_prefix("p0len ") {
                let v: Vec<usize> = rest
                    .split_whitespace()
                    .step_by(2)
                    .map(|x| x.parse().unwrap())
                    .collect();
                plen = [v[0], v[1], v[2]];
            } else if let Some(rest) = line.strip_prefix("q0len ") {
                let v: Vec<usize> = rest
                    .split_whitespace()
                    .step_by(2)
                    .map(|x| x.parse().unwrap())
                    .collect();
                qlen = [v[0], v[1], v[2]];
            } else if let Some(rest) = line.strip_prefix("sclen ") {
                sclen = rest.parse().unwrap();
            } else if let Some(rest) = line.strip_prefix("coeffs ") {
                coeffs = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("offs") {
                // "offs <hex>" or bare "offs" (mul3x3: empty)
                offs = unhex(rest.trim_start());
            } else if let Some(rest) = line.strip_prefix("p0 ") {
                p[0] = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("p1 ") {
                p[1] = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("p2 ") {
                p[2] = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("q0 ") {
                q[0] = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("q1 ") {
                q[1] = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("q2 ") {
                q[2] = unhex(rest);
            } else if let Some(rest) = line.strip_prefix("scratch") {
                // "scratch <hex>" or bare "scratch" (non-fsb: empty)
                scratch = unhex(rest.trim_start());
            } else {
                panic!("unrecognised fixture line: {line:?}");
            }
        }
        assert_eq!(p[0].len(), plen[0], "case {idx}: p0 length");
        assert_eq!(p[1].len(), plen[1], "case {idx}: p1 length");
        assert_eq!(p[2].len(), plen[2], "case {idx}: p2 length");
        assert_eq!(q[0].len(), qlen[0], "case {idx}: q0 length");
        assert_eq!(q[1].len(), qlen[1], "case {idx}: q1 length");
        assert_eq!(q[2].len(), qlen[2], "case {idx}: q2 length");
        assert_eq!(scratch.len(), sclen, "case {idx}: scratch length");
        assert_eq!(coeffs.len(), 144, "case {idx}: coeffs length");
        out.push(Case {
            kind,
            idx,
            w,
            h,
            bpp,
            ss,
            bpp2,
            ys,
            rs,
            ds,
            p,
            q,
            coeffs,
            offs,
            scratch,
        });
    }
    out
}

// -------------------------------------------------------------------- runner

fn check(kind: &str, idx: usize, got: &[u8], want: &[u8]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{kind} case {idx}: output length mismatch"
    );
    if got != want {
        let pos = got
            .iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{kind} case {idx}: mismatch at byte {pos}: got {:02x}, want {:02x}",
            got[pos], want[pos]
        );
    }
}

fn run_case(dsp: &ColorSpaceDSPContext, c: &Case) {
    let coeffs = parse_coeffs(&c.coeffs);
    match c.kind.as_str() {
        "yuv2rgb" => {
            let off = parse_off8(&c.offs);
            let mut r = vec![0i16; c.q[0].len() / 2];
            let mut g = vec![0i16; c.q[1].len() / 2];
            let mut b = vec![0i16; c.q[2].len() / 2];
            dsp.yuv2rgb[c.bpp][c.ss](
                &mut r, &mut g, &mut b, c.rs, &c.p[0], &c.p[1], &c.p[2],
                c.ys, c.w, c.h, &coeffs, &off,
            );
            check("yuv2rgb", c.idx, &i16_to_bytes(&r), &c.q[0]);
            check("yuv2rgb", c.idx, &i16_to_bytes(&g), &c.q[1]);
            check("yuv2rgb", c.idx, &i16_to_bytes(&b), &c.q[2]);
        }
        "rgb2yuv" => {
            let off = parse_off8(&c.offs);
            let r = bytes_to_i16(&c.p[0]);
            let g = bytes_to_i16(&c.p[1]);
            let b = bytes_to_i16(&c.p[2]);
            let mut y = vec![0u8; c.q[0].len()];
            let mut u = vec![0u8; c.q[1].len()];
            let mut v = vec![0u8; c.q[2].len()];
            dsp.rgb2yuv[c.bpp][c.ss](
                &mut y, &mut u, &mut v, c.ys, &r, &g, &b, c.rs, c.w, c.h,
                &coeffs, &off,
            );
            check("rgb2yuv", c.idx, &y, &c.q[0]);
            check("rgb2yuv", c.idx, &u, &c.q[1]);
            check("rgb2yuv", c.idx, &v, &c.q[2]);
        }
        "fsb" => {
            let off = parse_off8(&c.offs);
            let r = bytes_to_i16(&c.p[0]);
            let g = bytes_to_i16(&c.p[1]);
            let b = bytes_to_i16(&c.p[2]);
            let mut y = vec![0u8; c.q[0].len()];
            let mut u = vec![0u8; c.q[1].len()];
            let mut v = vec![0u8; c.q[2].len()];
            // vf_colorspace.c: luma scratch = w + 4 ints (original w),
            // chroma scratch = AV_CEIL_RSHIFT(w, SS_W) + 4 ints, each
            // passed with a one-element left pad.
            let lscratch = c.w + 4;
            let cscratch = ceil_rshift(c.w, ss_w_of(c.ss)) + 4;
            assert_eq!(
                c.scratch.len(),
                (2 * lscratch + 4 * cscratch) * 4,
                "fsb case {}: scratch length",
                c.idx
            );
            let mut s00 = vec![0i32; lscratch];
            let mut s01 = vec![0i32; lscratch];
            let mut s10 = vec![0i32; cscratch];
            let mut s11 = vec![0i32; cscratch];
            let mut s20 = vec![0i32; cscratch];
            let mut s21 = vec![0i32; cscratch];
            let mut scratch: [[&mut [i32]; 2]; 3] = [
                [&mut s00, &mut s01],
                [&mut s10, &mut s11],
                [&mut s20, &mut s21],
            ];
            dsp.rgb2yuv_fsb[c.bpp][c.ss](
                &mut y, &mut u, &mut v, c.ys, &r, &g, &b, c.rs, c.w, c.h,
                &coeffs, &off, &mut scratch,
            );
            check("fsb", c.idx, &y, &c.q[0]);
            check("fsb", c.idx, &u, &c.q[1]);
            check("fsb", c.idx, &v, &c.q[2]);
            let mut sb = Vec::with_capacity(c.scratch.len());
            for row in [&s00, &s01, &s10, &s11, &s20, &s21] {
                for &x in row {
                    sb.extend_from_slice(&x.to_ne_bytes());
                }
            }
            check("fsb-scratch", c.idx, &sb, &c.scratch);
        }
        "yuv2yuv" => {
            let off = parse_off16(&c.offs);
            let mut d0 = vec![0u8; c.q[0].len()];
            let mut d1 = vec![0u8; c.q[1].len()];
            let mut d2 = vec![0u8; c.q[2].len()];
            dsp.yuv2yuv[c.bpp][c.bpp2][c.ss](
                &mut d0, &mut d1, &mut d2, c.ds, &c.p[0], &c.p[1], &c.p[2],
                c.ys, c.w, c.h, &coeffs, &off,
            );
            check("yuv2yuv", c.idx, &d0, &c.q[0]);
            check("yuv2yuv", c.idx, &d1, &c.q[1]);
            check("yuv2yuv", c.idx, &d2, &c.q[2]);
        }
        "mul3x3" => {
            assert!(c.offs.is_empty(), "mul3x3 case {}: offs", c.idx);
            let m = parse_coeffs(&c.coeffs);
            let mut r = bytes_to_i16(&c.p[0]);
            let mut g = bytes_to_i16(&c.p[1]);
            let mut b = bytes_to_i16(&c.p[2]);
            (dsp.multiply3x3)(&mut r, &mut g, &mut b, c.rs, c.w, c.h, &m);
            check("mul3x3", c.idx, &i16_to_bytes(&r), &c.q[0]);
            check("mul3x3", c.idx, &i16_to_bytes(&g), &c.q[1]);
            check("mul3x3", c.idx, &i16_to_bytes(&b), &c.q[2]);
        }
        other => panic!("unknown case kind {other:?}"),
    }
}

// --------------------------------------------------------------------- tests

#[test]
fn oracle_colorspacedsp() {
    let bytes = unhex(FIXTURE.trim());
    let text = String::from_utf8(bytes).expect("fixture decodes as ASCII text");
    let cases = parse(&text);
    assert!(!cases.is_empty(), "fixture contains no cases");
    let dsp = ColorSpaceDSPContext::new();
    for c in &cases {
        run_case(&dsp, c);
    }
}

/// `ff_colorspacedsp_init` must wire every table entry to the scalar C
/// kernel of the matching name (the SIMD overrides are not ported).
#[test]
fn init_wires_scalar_c_kernels() {
    let mut dsp = ColorSpaceDSPContext::new();
    // Re-running the init must be idempotent and fill every entry.
    ff_colorspacedsp_init(&mut dsp);
    macro_rules! eq {
        ($a:expr, $b:expr) => {
            assert!(
                $a as *const () as usize == $b as *const () as usize,
                "table entry mismatch: {}",
                stringify!($a == $b)
            );
        };
    }
    eq!(dsp.yuv2rgb[BPP_8][SS_444], yuv2rgb_444p8_c);
    eq!(dsp.yuv2rgb[BPP_8][SS_422], yuv2rgb_422p8_c);
    eq!(dsp.yuv2rgb[BPP_8][SS_420], yuv2rgb_420p8_c);
    eq!(dsp.yuv2rgb[BPP_10][SS_444], yuv2rgb_444p10_c);
    eq!(dsp.yuv2rgb[BPP_10][SS_422], yuv2rgb_422p10_c);
    eq!(dsp.yuv2rgb[BPP_10][SS_420], yuv2rgb_420p10_c);
    eq!(dsp.yuv2rgb[BPP_12][SS_444], yuv2rgb_444p12_c);
    eq!(dsp.yuv2rgb[BPP_12][SS_422], yuv2rgb_422p12_c);
    eq!(dsp.yuv2rgb[BPP_12][SS_420], yuv2rgb_420p12_c);
    eq!(dsp.rgb2yuv[BPP_8][SS_444], rgb2yuv_444p8_c);
    eq!(dsp.rgb2yuv[BPP_8][SS_422], rgb2yuv_422p8_c);
    eq!(dsp.rgb2yuv[BPP_8][SS_420], rgb2yuv_420p8_c);
    eq!(dsp.rgb2yuv[BPP_10][SS_444], rgb2yuv_444p10_c);
    eq!(dsp.rgb2yuv[BPP_10][SS_422], rgb2yuv_422p10_c);
    eq!(dsp.rgb2yuv[BPP_10][SS_420], rgb2yuv_420p10_c);
    eq!(dsp.rgb2yuv[BPP_12][SS_444], rgb2yuv_444p12_c);
    eq!(dsp.rgb2yuv[BPP_12][SS_422], rgb2yuv_422p12_c);
    eq!(dsp.rgb2yuv[BPP_12][SS_420], rgb2yuv_420p12_c);
    eq!(dsp.rgb2yuv_fsb[BPP_8][SS_444], rgb2yuv_fsb_444p8_c);
    eq!(dsp.rgb2yuv_fsb[BPP_8][SS_422], rgb2yuv_fsb_422p8_c);
    eq!(dsp.rgb2yuv_fsb[BPP_8][SS_420], rgb2yuv_fsb_420p8_c);
    eq!(dsp.rgb2yuv_fsb[BPP_10][SS_444], rgb2yuv_fsb_444p10_c);
    eq!(dsp.rgb2yuv_fsb[BPP_10][SS_422], rgb2yuv_fsb_422p10_c);
    eq!(dsp.rgb2yuv_fsb[BPP_10][SS_420], rgb2yuv_fsb_420p10_c);
    eq!(dsp.rgb2yuv_fsb[BPP_12][SS_444], rgb2yuv_fsb_444p12_c);
    eq!(dsp.rgb2yuv_fsb[BPP_12][SS_422], rgb2yuv_fsb_422p12_c);
    eq!(dsp.rgb2yuv_fsb[BPP_12][SS_420], rgb2yuv_fsb_420p12_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_8][SS_444], yuv2yuv_444p8to8_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_8][SS_422], yuv2yuv_422p8to8_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_8][SS_420], yuv2yuv_420p8to8_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_10][SS_444], yuv2yuv_444p8to10_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_10][SS_422], yuv2yuv_422p8to10_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_10][SS_420], yuv2yuv_420p8to10_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_12][SS_444], yuv2yuv_444p8to12_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_12][SS_422], yuv2yuv_422p8to12_c);
    eq!(dsp.yuv2yuv[BPP_8][BPP_12][SS_420], yuv2yuv_420p8to12_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_8][SS_444], yuv2yuv_444p10to8_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_8][SS_422], yuv2yuv_422p10to8_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_8][SS_420], yuv2yuv_420p10to8_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_10][SS_444], yuv2yuv_444p10to10_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_10][SS_422], yuv2yuv_422p10to10_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_10][SS_420], yuv2yuv_420p10to10_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_12][SS_444], yuv2yuv_444p10to12_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_12][SS_422], yuv2yuv_422p10to12_c);
    eq!(dsp.yuv2yuv[BPP_10][BPP_12][SS_420], yuv2yuv_420p10to12_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_8][SS_444], yuv2yuv_444p12to8_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_8][SS_422], yuv2yuv_422p12to8_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_8][SS_420], yuv2yuv_420p12to8_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_10][SS_444], yuv2yuv_444p12to10_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_10][SS_422], yuv2yuv_422p12to10_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_10][SS_420], yuv2yuv_420p12to10_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_12][SS_444], yuv2yuv_444p12to12_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_12][SS_422], yuv2yuv_422p12to12_c);
    eq!(dsp.yuv2yuv[BPP_12][BPP_12][SS_420], yuv2yuv_420p12to12_c);
    eq!(dsp.multiply3x3, multiply3x3_c);
}
