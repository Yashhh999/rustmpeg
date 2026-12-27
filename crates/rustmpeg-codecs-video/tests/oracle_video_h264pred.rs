//! Oracle tests for `libavcodec/h264pred.c` + `libavcodec/h264pred_template.c`
//! + `libavcodec/bit_depth_template.c` (FFmpeg `release/9.1`).
//!
//! # Oracles
//!
//! 1. **Compiled-C oracle (primary).** `tests/h264pred/h264pred_golden.txt`
//!    was produced by compiling the *real* release/9.1 `h264pred.c`,
//!    `h264pred_template.c`, `bit_depth_template.c` and `mathtables.c` with
//!    gcc 15 (x86-64, `-O2 -fno-strict-aliasing`) against the real release/9.1
//!    headers from a configured FFmpeg source tree (`config.h` with
//!    `ARCH_X86=0`, so the scalar C path is used).  For every
//!    `(codec_id, bit_depth, chroma_format_idc)` configuration and every
//!    function pointer `ff_h264_pred_init` installs, a deterministic
//!    pseudo-random boundary is pushed through the kernel and the visible
//!    output block is recorded.  627 records cover:
//!
//!    * 12 configurations: H.264 / SVQ3 / RV40 / VP8 / VP7 at 8-bit,
//!      H.264 / RV40 at 8-bit with `chroma_format_idc = 2`, and H.264 at
//!      9 / 10 / 12 / 14-bit (plus 10-bit `chroma_format_idc = 2`);
//!    * all four prediction tables (`pred4x4[15]`, `pred8x8l[12]`,
//!      `pred8x8[11]`, `pred16x16[9]`) and all five residual-adding tables
//!      (`pred4x4_add[2]`, `pred8x8l_add[2]`, `pred8x8l_filter_add[2]`,
//!      `pred8x8_add[3]`, `pred16x16_add[3]`);
//!    * the `memset(..., 0)` zeroing of the coefficient block (the post-call
//!      block is part of each `pa*` record).
//!
//!    Record format (one per line, whitespace separated):
//!
//!    ```text
//!    <cfg> <table> <index> <case> <pre_hex> <post_hex> [<blk_hex>]
//!    ```
//!
//!    * `pre_hex`: 33 pixels - the top row `x = -1..15` at `y = -1`, then the
//!      left column `x = -1` at `y = 0..15` (the complete read set of every
//!      kernel; the top-right pixels are `top[4..11]`).
//!    * `post_hex`: the visible output block (4x4 / 8x8 / 8x16 / 16x16).
//!    * `blk_hex` (`pa*` only): the residual block *after* the call.
//!    * Pixels are `%02x` (8-bit) or `%04x` (native-endian `u16` value,
//!      big-endian digit order); coefficients `%04x` (`i16`) / `%08x`
//!      (`i32`).
//!
//! 2. **Hand-computed KATs** for representative kernels at 8-bit and high
//!    bit depth.
//!
//! 3. **Init-dispatch KATs** pinning the exact `ff_h264_pred_init` table
//!    layout (which entries are installed for which codec / bit depth).
//!
//! 4. **Live CLI oracle.** Walks `PATH` for a real `ffmpeg` / `ffprobe`
//!    (skipping any binary whose `-version` mentions `rustmpeg`, honouring
//!    `ORACLE_FFMPEG` / `ORACLE_FFPROBE`).  When present, the embedded
//!    baseline-I H.264 stream is decoded by the real binary with
//!    `-cpuflags 0` and compared pixel-exact against the embedded reference
//!    planes; the crate's own H.264 decoder (included via `#[path]`, the same
//!    pattern as `oracle_h264.rs`) is compared against the same reference.
//!    That is a three-way end-to-end check of the H.264 intra-prediction
//!    path.  `ffmpeg`'s CLI has no surface that dumps raw intra-prediction
//!    output, so the *direct* `h264pred` oracle is the compiled-C fixture
//!    above; the live check is the closest CLI-level oracle available.
//!
//! # Traps found while porting
//!
//! * `pred8x8_dc` / `pred8x16_dc` compute all quadrant splats from the
//!   **accumulated** `dc0..dc4`; a naive Rust shadowing of `dc1`/`dc2`/
//!   `dc3`/`dc4` with the splatted values silently corrupts the cross-
//!   quadrant entries (`dc3splat = (dc1 + dc2 + 4) >> 3`,
//!   `dc4splat = (dc3 + 2) >> 2`, ...).  The port keeps the accumulators and
//!   the splats in separate bindings.
//! * `pred4x4_horizontal_up` and `pred4x4_horizontal_vp8` contain the
//!   upstream `(l2 + 2*l3 + l3 + 2) >> 2` typo (second `l3` should be `l4`).
//! * The `*_add` / `*_filter_add` kernels truncate the accumulator to the
//!   `pixel` type after *every* residual addition.
//! * `pred4x4_vertical_left_rv40` takes an `l0` parameter that the C never
//!   uses.
//! * `ff_h264_pred_init` installs `DC_128_PRED` for VP7 but *not* VP8
//!   (`codec_id != AV_CODEC_ID_VP8`), and installs the RV40-style
//!   `pred8x8_dc_rv40` / `left_dc_rv40` / `top_dc_rv40` for **all** of
//!   RV40, VP7 and VP8 at 8-bit.
//! * The C header declares `int16_t *block` for the `*_add` tables, but for
//!   `BIT_DEPTH > 8` the real functions take `int32_t *` (the upstream
//!   assignment is an incompatible-pointer-type warning).  The Rust API
//!   models this correctly with `DctCoef` (`i16` / `i32`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::module_name_repetitions,
    clippy::unnecessary_cast
)]

use std::path::PathBuf;
use std::process::{Command, Stdio};

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_RV40, AV_CODEC_ID_SVQ3, AV_CODEC_ID_VP7, AV_CODEC_ID_VP8,
};
use rustmpeg_codecs_video::h264pred::{
    ff_h264_pred_init_8, ff_h264_pred_init_16, DctCoef, H264PredContext, ALZHEIMER_DC_L00_PRED8x8,
    ALZHEIMER_DC_L0T_PRED8x8, ALZHEIMER_DC_0L0_PRED8x8, ALZHEIMER_DC_0LT_PRED8x8, DC_127_PRED,
    DC_127_PRED8x8, DC_128_PRED, DC_129_PRED, DC_129_PRED8x8, DC_PRED8x8,
    DIAG_DOWN_LEFT_PRED_RV40_NODOWN, HOR_UP_PRED_RV40_NODOWN, HOR_VP8_PRED, LEFT_DC_PRED,
    TM_VP8_PRED, VERT_LEFT_PRED_RV40_NODOWN, VERT_VP8_PRED,
};

// ============================================================================
// Buffer layout (must match the C oracle harness)
// ============================================================================

const W: usize = 32;
const SRC_BYTE: usize = 512;
const RAW_SZ: usize = 4096;

/// Byte width of one pixel for a bit depth.
fn pix_width(bd: u32) -> usize {
    if bd > 8 {
        2
    } else {
        1
    }
}

/// Extract the bit depth from a configuration name (`h264_10_cf2` -> 10).
fn cfg_bd(name: &str) -> u32 {
    for part in name.split('_').rev() {
        if let Ok(v) = part.parse::<u32>() {
            return v;
        }
    }
    panic!("bad cfg name {name}");
}

/// `(codec_id, chroma_format_idc)` for a configuration name.
fn cfg_codec_chroma(name: &str) -> (i32, i32) {
    let cf = if name.ends_with("_cf2") { 2 } else { 1 };
    let codec = if name.starts_with("h264") {
        AV_CODEC_ID_H264
    } else if name.starts_with("svq3") {
        AV_CODEC_ID_SVQ3
    } else if name.starts_with("rv40") {
        AV_CODEC_ID_RV40
    } else if name.starts_with("vp8") {
        AV_CODEC_ID_VP8
    } else if name.starts_with("vp7") {
        AV_CODEC_ID_VP7
    } else {
        panic!("bad cfg name {name}");
    };
    (codec, cf)
}

/// Visible output block dimensions for a table name.
fn post_dims(table: &str) -> (usize, usize) {
    match table {
        "p4" | "pa4" => (4, 4),
        "p8l" | "pa8l" | "paf" => (8, 8),
        "p8" | "pa8" => (8, 16),
        "p16" | "pa16" => (16, 16),
        _ => panic!("bad table {table}"),
    }
}

/// Residual block length for a table name (`None` for prediction tables).
///
/// `pa8` (8x16) needs 128 coefficients: the C drivers address
/// `block + i*16` for `i = 0..7`.
fn blk_len(table: &str) -> Option<usize> {
    match table {
        "pa4" => Some(16),
        "pa8l" | "paf" => Some(64),
        "pa8" => Some(128),
        "pa16" => Some(256),
        _ => None,
    }
}

// ============================================================================
// Hex / pixel helpers
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "odd hex length");
    (0..b.len())
        .step_by(2)
        .map(|i| {
            let hi = (b[i] as char).to_digit(16).unwrap_or_else(|| panic!("bad hex at {i}"));
            let lo = (b[i + 1] as char).to_digit(16).unwrap_or_else(|| panic!("bad hex at {i}"));
            ((hi << 4) | lo) as u8
        })
        .collect()
}

/// Parse a run of `2*pix_width`-char hex pixels into native-endian values.
fn parse_pix(s: &str, bd: u32) -> Vec<u16> {
    let w = pix_width(bd);
    let chars: Vec<char> = s.chars().collect();
    assert_eq!(chars.len() % (2 * w), 0, "pixel hex length");
    let mut out = Vec::with_capacity(chars.len() / (2 * w));
    for i in 0..chars.len() / (2 * w) {
        let chunk: String = chars[i * 2 * w..(i + 1) * 2 * w].iter().collect();
        out.push(u16::from_str_radix(&chunk, 16).unwrap_or_else(|_| panic!("bad pixel hex {chunk}")));
    }
    out
}

/// Parse a run of coefficient hex values (`%04x` i16 / `%08x` i32).
fn parse_blk(s: &str, bd: u32) -> Vec<u32> {
    let w = if bd > 8 { 8 } else { 4 };
    let chars: Vec<char> = s.chars().collect();
    assert_eq!(chars.len() % w, 0, "block hex length");
    let mut out = Vec::with_capacity(chars.len() / w);
    for i in 0..chars.len() / w {
        let chunk: String = chars[i * w..(i + 1) * w].iter().collect();
        out.push(u32::from_str_radix(&chunk, 16).unwrap_or_else(|_| panic!("bad blk hex {chunk}")));
    }
    out
}

#[inline]
fn set_pix(raw: &mut [u8], v: u16, x: i32, y: i32, ps: usize, stride: isize) {
    let i = (SRC_BYTE as i32 + x * ps as i32 + y * stride as i32) as usize;
    if ps == 1 {
        raw[i] = v as u8;
    } else {
        let e = v.to_ne_bytes();
        raw[i] = e[0];
        raw[i + 1] = e[1];
    }
}

#[inline]
fn get_pix(raw: &[u8], x: i32, y: i32, ps: usize, stride: isize) -> u16 {
    let i = (SRC_BYTE as i32 + x * ps as i32 + y * stride as i32) as usize;
    if ps == 1 {
        raw[i] as u16
    } else {
        u16::from_ne_bytes([raw[i], raw[i + 1]])
    }
}

/// The C oracle's xorshift32 (`rs ^= rs<<13; rs ^= rs>>17; rs ^= rs<<5`).
struct Xs(u32);
impl Xs {
    fn new(seed: u32) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

// ============================================================================
// Dispatch
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn dispatch<T: DctCoef>(
    ctx: &H264PredContext<T>,
    table: &str,
    idx: usize,
    raw: &mut [u8],
    tr: &[u8],
    stride: isize,
    blk: &mut [T],
    offsets: &[i32],
    tl: bool,
    trf: bool,
) {
    match table {
        "p4" => ctx.pred4x4[idx].expect("pred4x4 not installed")(raw, SRC_BYTE, tr, stride),
        "p8l" => ctx.pred8x8l[idx].expect("pred8x8l not installed")(raw, SRC_BYTE, tl, trf, stride),
        "p8" => ctx.pred8x8[idx].expect("pred8x8 not installed")(raw, SRC_BYTE, stride),
        "p16" => ctx.pred16x16[idx].expect("pred16x16 not installed")(raw, SRC_BYTE, stride),
        "pa4" => ctx.pred4x4_add[idx].expect("pred4x4_add not installed")(raw, SRC_BYTE, blk, stride),
        "pa8l" => ctx.pred8x8l_add[idx].expect("pred8x8l_add not installed")(raw, SRC_BYTE, blk, stride),
        "paf" => ctx.pred8x8l_filter_add[idx].expect("pred8x8l_filter_add not installed")(
            raw, SRC_BYTE, blk, tl, trf, stride,
        ),
        "pa8" => ctx.pred8x8_add[idx].expect("pred8x8_add not installed")(
            raw, SRC_BYTE, offsets, blk, stride,
        ),
        "pa16" => ctx.pred16x16_add[idx].expect("pred16x16_add not installed")(
            raw, SRC_BYTE, offsets, blk, stride,
        ),
        _ => panic!("bad table {table}"),
    }
}

/// Byte offsets of the `n` 4x4 sub-blocks of an 8x8 / 16x16 block.
fn make_offsets(n: usize, ps: usize, stride: isize) -> Vec<i32> {
    let cols = if n == 4 { 2 } else { 4 };
    (0..n)
        .map(|i| {
            let x = (i % cols) * 4;
            let y = (i / cols) * 4;
            (x * ps) as i32 + (y as isize * stride) as i32
        })
        .collect()
}

/// 8x16 chroma layout: the C drivers read `block_offset[0..3]` (top 8x8) and
/// `block_offset[8..11]` (bottom 8x8); `[4..7]` are unused.
fn make_offsets_8x16(ps: usize, stride: isize) -> Vec<i32> {
    let mut off = vec![0i32; 16];
    for i in 0..4 {
        let x = (i % 2) * 4;
        let y = (i / 2) * 4;
        off[i] = (x * ps) as i32 + (y as isize * stride) as i32;
        off[i + 8] = (x * ps) as i32 + ((y + 8) as isize * stride) as i32;
    }
    off
}

// ============================================================================
// 1. Compiled-C oracle differential test
// ============================================================================

fn asset(dir: &str, name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    String::from_utf8(std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())))
        .unwrap()
}

#[test]
fn golden_matches_compiled_c_oracle() {
    let txt = asset("h264pred", "h264pred_golden.txt");
    let mut records = 0usize;
    for line in txt.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        assert!((f.len() == 6 || f.len() == 7), "bad record: {line}");
        let cfg = f[0];
        let table = f[1];
        let idx: usize = f[2].parse().unwrap();
        let case: u32 = f[3].parse().unwrap();
        let bd = cfg_bd(cfg);
        let ps = pix_width(bd);
        let stride = (W * ps) as isize;
        let pre = parse_pix(f[4], bd);
        let post = parse_pix(f[5], bd);
        let (bw, bh) = post_dims(table);
        assert_eq!(pre.len(), 33, "pre length for {cfg} {table}");
        assert_eq!(post.len(), bw * bh, "post length for {cfg} {table}");
        let blk = blk_len(table).map(|_n| parse_blk(f[6], bd));
        if let Some(b) = &blk {
            assert_eq!(b.len(), blk_len(table).unwrap());
        }

        let (codec, chroma) = cfg_codec_chroma(cfg);
        let ctx8 = ff_h264_pred_init_8(codec, chroma);
        let ctx16 = if bd > 8 {
            Some(ff_h264_pred_init_16(bd, codec, chroma))
        } else {
            None
        };

        // Reconstruct the padded plane: top row, left column, zero block.
        let mut raw = vec![0u8; RAW_SZ];
        for (i, x) in (-1..=15i32).enumerate() {
            set_pix(&mut raw, pre[i], x, -1, ps, stride);
        }
        for (i, y) in (0..=15i32).enumerate() {
            set_pix(&mut raw, pre[17 + i], -1, y, ps, stride);
        }
        // The C passes topright = src + 4 pixels (top[4..11]).
        let mut tr = vec![0u8; 8 * ps];
        for i in 0..8 {
            let v = get_pix(&raw, 4 + i as i32, -1, ps, stride);
            if ps == 1 {
                tr[i] = v as u8;
            } else {
                let e = v.to_ne_bytes();
                tr[2 * i] = e[0];
                tr[2 * i + 1] = e[1];
            }
        }

        let tl = case & 1 != 0;
        let trf = (case >> 1) & 1 != 0;
        let offsets = if table == "pa8" {
            make_offsets_8x16(ps, stride)
        } else if table == "pa16" {
            make_offsets(16, ps, stride)
        } else {
            Vec::new()
        };

        if bd == 8 {
            let n = blk_len(table).unwrap_or(0);
            let mut xs = Xs::new(0xdeadbeefu32 ^ case.wrapping_mul(40503).wrapping_add(7));
            let mut blkv: Vec<i16> = (0..n)
                .map(|_| (xs.next() & 0xFFFF) as u16 as i16)
                .collect();
            dispatch::<i16>(&ctx8, table, idx, &mut raw, &tr, stride, &mut blkv, &offsets, tl, trf);
            if let Some(want) = &blk {
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(blkv[i] as u16, *w as u16, "blk zeroing {cfg} {table} {idx}");
                }
            }
        } else {
            let ctx16 = ctx16.as_ref().expect("high-bit-depth context");
            let n = blk_len(table).unwrap_or(0);
            let mut xs = Xs::new(0xdeadbeefu32 ^ case.wrapping_mul(40503).wrapping_add(7));
            let mut blkv: Vec<i32> = (0..n).map(|_| xs.next() as i32).collect();
            dispatch::<i32>(ctx16, table, idx, &mut raw, &tr, stride, &mut blkv, &offsets, tl, trf);
            if let Some(want) = &blk {
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(blkv[i] as u32, *w, "blk zeroing {cfg} {table} {idx}");
                }
            }
        }

        for y in 0..bh {
            for x in 0..bw {
                let got = get_pix(&raw, x as i32, y as i32, ps, stride);
                let want = post[y * bw + x];
                assert_eq!(
                    got, want,
                    "cfg={cfg} table={table} idx={idx} case={case} at ({x},{y})"
                );
            }
        }
        records += 1;
    }
    assert_eq!(records, 627, "record count");
}

// ============================================================================
// 2. Hand-computed KATs
// ============================================================================

/// Build a 4x4 plane with the given top / left / topleft boundary.
fn plane4(top: [u16; 4], left: [u16; 4], _lt: u16) -> Vec<u8> {
    let mut raw = vec![0u8; RAW_SZ];
    let stride = W as isize;
    for (i, x) in (0..4).enumerate() {
        set_pix(&mut raw, top[i], x as i32, -1, 1, stride);
    }
    for (i, y) in (0..4).enumerate() {
        set_pix(&mut raw, left[i], -1, y as i32, 1, stride);
    }
    raw
}

fn render4(raw: &[u8]) -> String {
    let stride = W as isize;
    let mut s = String::new();
    for y in 0..4 {
        for x in 0..4 {
            s.push_str(&format!("{:02x}", get_pix(raw, x, y, 1, stride)));
        }
    }
    s
}

#[test]
fn kat_4x4_vertical() {
    let mut raw = plane4([10, 20, 30, 40], [1, 2, 3, 4], 5);
    rustmpeg_codecs_video::h264pred::pred4x4_vertical::<8>(&mut raw, SRC_BYTE, &[], W as isize);
    assert_eq!(render4(&raw), "0a141e280a141e280a141e280a141e28");
}

#[test]
fn kat_4x4_horizontal() {
    let mut raw = plane4([10, 20, 30, 40], [1, 2, 3, 4], 5);
    rustmpeg_codecs_video::h264pred::pred4x4_horizontal::<8>(&mut raw, SRC_BYTE, &[], W as isize);
    assert_eq!(render4(&raw), "01010101020202020303030304040404");
}

#[test]
fn kat_4x4_dc() {
    let mut raw = plane4([10, 20, 30, 40], [1, 2, 3, 4], 5);
    rustmpeg_codecs_video::h264pred::pred4x4_dc::<8>(&mut raw, SRC_BYTE, &[], W as isize);
    // (10+20+30+40 + 1+2+3+4 + 4) >> 3 = 114 >> 3 = 14
    assert_eq!(render4(&raw), "0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e");
}

#[test]
fn kat_4x4_down_left() {
    let mut raw = plane4([10, 20, 30, 40], [1, 2, 3, 4], 5);
    // topright = [50, 60, 70, 80]
    let tr: Vec<u8> = vec![50, 60, 70, 80];
    rustmpeg_codecs_video::h264pred::pred4x4_down_left::<8>(&mut raw, SRC_BYTE, &tr, W as isize);
    // (0,0) = (t0 + t2 + 2*t1 + 2)>>2 = (10+30+40+2)>>2 = 82>>2 = 20
    // (3,3) = (t6 + 3*t7 + 2)>>2 = (70+240+2)>>2 = 312>>2 = 78
    let s = render4(&raw);
    assert_eq!(&s[0..2], "14", "pred4x4_down_left (0,0)");
    assert_eq!(&s[30..32], "4e", "pred4x4_down_left (3,3)");
}

#[test]
fn kat_16x16_dc() {
    let mut raw = vec![0u8; RAW_SZ];
    let stride = W as isize;
    for i in 0..16 {
        set_pix(&mut raw, (i + 1) as u16, i as i32, -1, 1, stride);
        set_pix(&mut raw, (i + 1) as u16, -1, i as i32, 1, stride);
    }
    rustmpeg_codecs_video::h264pred::pred16x16_dc::<8>(&mut raw, SRC_BYTE, stride);
    // (136 + 136 + 16) >> 5 = 288 >> 5 = 9
    let mut s = String::new();
    for y in 0..16 {
        for x in 0..16 {
            s.push_str(&format!("{:02x}", get_pix(&raw, x, y, 1, stride)));
        }
    }
    assert_eq!(s, "09".repeat(256));
}

#[test]
fn kat_16x16_128_dc_highbd() {
    let mut raw = vec![0u8; RAW_SZ];
    let stride = (W * 2) as isize;
    rustmpeg_codecs_video::h264pred::pred16x16_128_dc::<14>(&mut raw, SRC_BYTE, stride);
    let mut s = String::new();
    for y in 0..16 {
        for x in 0..16 {
            s.push_str(&format!("{:04x}", get_pix(&raw, x, y, 2, stride)));
        }
    }
    assert_eq!(s, "2000".repeat(256));
}

#[test]
fn kat_4x4_dc_highbd() {
    let mut raw = vec![0u8; RAW_SZ];
    let stride = (W * 2) as isize;
    let top = [100u16, 200, 300, 400];
    let left = [1u16, 2, 3, 4];
    for (i, x) in (0..4).enumerate() {
        set_pix(&mut raw, top[i], x as i32, -1, 2, stride);
    }
    for (i, y) in (0..4).enumerate() {
        set_pix(&mut raw, left[i], -1, y as i32, 2, stride);
    }
    rustmpeg_codecs_video::h264pred::pred4x4_dc::<10>(&mut raw, SRC_BYTE, &[], stride);
    // (100+200+300+400 + 1+2+3+4 + 4) >> 3 = 1014 >> 3 = 126
    let mut s = String::new();
    for y in 0..4 {
        for x in 0..4 {
            s.push_str(&format!("{:04x}", get_pix(&raw, x, y, 2, stride)));
        }
    }
    assert_eq!(s, "007e".repeat(16));
}

// ============================================================================
// 3. Init-dispatch KATs
// ============================================================================

fn some_count<T>(a: &[Option<T>]) -> usize {
    a.iter().filter(|x| x.is_some()).count()
}

#[test]
fn init_dispatch_matches_c() {
    // H.264 8-bit: 12 pred4x4 (DC_128 installed, 127/129 not), 11 pred8x8,
    // 7 pred16x16 (127/129 not), 12 pred8x8l.
    let h = ff_h264_pred_init_8(AV_CODEC_ID_H264, 1);
    assert_eq!(some_count(&h.pred4x4), 12);
    assert!(h.pred4x4[DC_128_PRED].is_some());
    assert!(h.pred4x4[DC_127_PRED].is_none());
    assert!(h.pred4x4[DC_129_PRED].is_none());
    assert_eq!(some_count(&h.pred8x8), 11);
    assert_eq!(some_count(&h.pred16x16), 7);
    assert!(h.pred16x16[DC_127_PRED8x8].is_none());
    assert_eq!(some_count(&h.pred8x8l), 12);
    assert_eq!(some_count(&h.pred4x4_add), 2);
    assert_eq!(some_count(&h.pred8x8l_add), 2);
    assert_eq!(some_count(&h.pred8x8l_filter_add), 2);
    assert_eq!(some_count(&h.pred8x8_add), 2);
    assert_eq!(some_count(&h.pred16x16_add), 2);

    // SVQ3: same counts, but pred4x4[3] / pred16x16[3] are the SVQ3 variants.
    let s = ff_h264_pred_init_8(AV_CODEC_ID_SVQ3, 1);
    assert_eq!(some_count(&s.pred4x4), 12);
    assert_eq!(some_count(&s.pred16x16), 7);

    // RV40 8-bit: all 15 pred4x4 (the three NODOWN variants), 7 pred8x8
    // (DC_PRED8x8/LEFT_DC/TOP_DC are the rv40 style; ALZHEIMER unset).
    let r = ff_h264_pred_init_8(AV_CODEC_ID_RV40, 1);
    assert_eq!(some_count(&r.pred4x4), 15);
    assert!(r.pred4x4[DIAG_DOWN_LEFT_PRED_RV40_NODOWN].is_some());
    assert!(r.pred4x4[HOR_UP_PRED_RV40_NODOWN].is_some());
    assert!(r.pred4x4[VERT_LEFT_PRED_RV40_NODOWN].is_some());
    assert_eq!(some_count(&r.pred8x8), 7);
    assert!(r.pred8x8[DC_PRED8x8].is_some());
    assert!(r.pred8x8[ALZHEIMER_DC_L0T_PRED8x8].is_none());
    assert_eq!(some_count(&r.pred16x16), 7);

    // VP8 8-bit: 14 pred4x4 (DC_128 NOT installed; 127/129/TM_VP8/HOR_VP8
    // installed), 9 pred8x8 (7,8 = 127/129), 9 pred16x16 (7,8 = 127/129).
    let v = ff_h264_pred_init_8(AV_CODEC_ID_VP8, 1);
    assert_eq!(some_count(&v.pred4x4), 14);
    assert!(v.pred4x4[DC_128_PRED].is_none());
    assert!(v.pred4x4[DC_127_PRED].is_some());
    assert!(v.pred4x4[DC_129_PRED].is_some());
    assert!(v.pred4x4[TM_VP8_PRED].is_some());
    assert!(v.pred4x4[LEFT_DC_PRED].is_some()); // index 9, overwritten by TM_VP8
    assert!(v.pred4x4[VERT_VP8_PRED].is_some()); // index 10, overwritten by vertical
    assert!(v.pred4x4[HOR_VP8_PRED].is_some()); // index 14
    assert_eq!(some_count(&v.pred8x8), 9);
    assert!(v.pred8x8[DC_127_PRED8x8].is_some());
    assert!(v.pred8x8[DC_129_PRED8x8].is_some());
    assert_eq!(some_count(&v.pred16x16), 9);
    assert!(v.pred16x16[DC_127_PRED8x8].is_some());

    // VP7 8-bit: DC_128 IS installed (codec_id != VP8), 15 pred4x4.
    let p = ff_h264_pred_init_8(AV_CODEC_ID_VP7, 1);
    assert_eq!(some_count(&p.pred4x4), 15);
    assert!(p.pred4x4[DC_128_PRED].is_some());
    assert_eq!(some_count(&p.pred8x8), 9);

    // chroma_format_idc = 2: pred8x8 table uses the 8x16 variants.
    let c2 = ff_h264_pred_init_8(AV_CODEC_ID_H264, 2);
    assert_eq!(some_count(&c2.pred8x8), 11);
    assert_eq!(some_count(&c2.pred8x8_add), 2);

    // High bit depth: 12 pred4x4, 11 pred8x8, 9 pred16x16, ALZHEIMER set.
    let h10 = ff_h264_pred_init_16(10, AV_CODEC_ID_H264, 1);
    assert_eq!(some_count(&h10.pred4x4), 12);
    assert!(h10.pred4x4[DC_128_PRED].is_some());
    assert_eq!(some_count(&h10.pred8x8), 11);
    assert!(h10.pred8x8[ALZHEIMER_DC_L0T_PRED8x8].is_some());
    assert!(h10.pred8x8[ALZHEIMER_DC_0LT_PRED8x8].is_some());
    assert!(h10.pred8x8[ALZHEIMER_DC_L00_PRED8x8].is_some());
    assert!(h10.pred8x8[ALZHEIMER_DC_0L0_PRED8x8].is_some());
    // H.264 installs 7 pred16x16 entries; 127/129 are VP7/VP8-only.
    assert_eq!(some_count(&h10.pred16x16), 7);
    let h14 = ff_h264_pred_init_16(14, AV_CODEC_ID_H264, 1);
    assert_eq!(some_count(&h14.pred4x4), 12);
    assert_eq!(some_count(&h14.pred8x8), 11);
    assert_eq!(some_count(&h14.pred16x16), 7);
    let h10c2 = ff_h264_pred_init_16(10, AV_CODEC_ID_H264, 2);
    assert_eq!(some_count(&h10c2.pred8x8), 11);

    // Unsupported bit depths panic (the C switch has no default).  Silence the
    // panic hook for the expected panic so the test output stays clean.
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(|| ff_h264_pred_init_16(11, AV_CODEC_ID_H264, 1));
    std::panic::set_hook(prev);
    assert!(r.is_err());
}

// ============================================================================
// 4. Live CLI oracle (PATH walk, skip rustmpeg builds)
// ============================================================================

/// Walk `PATH` for a real `ffmpeg` / `ffprobe`, skipping any binary whose
/// `-version` mentions `rustmpeg`.  `ORACLE_FFMPEG` / `ORACLE_FFPROBE`
/// override the search.
fn system_bin(name: &str, env_var: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env_var) {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    let exts: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat", ""] } else { &[""] };
    for dir in std::env::split_paths(&path) {
        for ext in exts {
            let cand = dir.join(format!("{name}{ext}"));
            if !cand.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            let text = String::from_utf8_lossy(&out.stdout);
            let text2 = String::from_utf8_lossy(&out.stderr);
            let all = format!("{text}{text2}");
            if all.to_lowercase().contains("rustmpeg") {
                continue;
            }
            if all.contains("ffmpeg version") || all.contains("ffprobe version") {
                return Some(cand);
            }
        }
    }
    None
}

fn decode_with_ffmpeg(ffmpeg: &PathBuf, pkt: &[u8]) -> Option<Vec<u8>> {
    let mut child = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-cpuflags",
            "0",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    if let Some(mut si) = child.stdin.take() {
        use std::io::Write;
        si.write_all(pkt).ok()?;
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        eprintln!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        return None;
    }
    Some(out.stdout)
}

/// End-to-end H.264 intra-prediction-path check against the real binary.
///
/// Skipped when no real `ffmpeg` is on `PATH`.
#[test]
fn live_cli_ffmpeg_h264_prediction_path() {
    let Some(ffmpeg) = system_bin("ffmpeg", "ORACLE_FFMPEG") else {
        eprintln!("live_cli_ffmpeg_h264_prediction_path: no real ffmpeg on PATH, skipping");
        return;
    };
    let pkt = hex_bytes(include_str!("h264_baseline_i_pkt.hex"));
    let reference = hex_bytes(include_str!("h264_baseline_i_ref.hex"));

    // (a) the real binary decodes the embedded stream to the embedded reference
    let got = decode_with_ffmpeg(&ffmpeg, &pkt).expect("ffmpeg decode");
    assert_eq!(
        got, reference,
        "ffmpeg -cpuflags 0 decode of h264_baseline_i does not match the reference"
    );

    // (b) the crate's H.264 decoder (included via #[path], the same pattern as
    //     oracle_h264.rs) decodes to the same reference: a three-way check of
    //     the H.264 intra-prediction path.
    #[path = "../src/h264.rs"]
    mod h264;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::Decoder;
    use rustmpeg_util::AVPacket;

    let mut par = AVCodecParameters::new(rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = Vec::new();
    let mut d = h264::H264Decoder::new();
    d.open(&par).expect("h264 open");
    let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
    let _ = d.send_packet(None);
    let mut planes = Vec::new();
    while let Ok(f) = d.receive_frame() {
        let w = f.width as usize;
        let h = f.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        for (p, (pw, ph)) in [(0usize, (w, h)), (1, (cw, ch)), (2, (cw, ch))] {
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                for x in 0..pw {
                    planes.push(plane[y * ls + x]);
                }
            }
        }
    }
    assert!(!planes.is_empty(), "h264 decoder produced no frames");
    assert_eq!(
        planes, reference,
        "rustmpeg H.264 decoder does not match the ffmpeg reference"
    );
}
