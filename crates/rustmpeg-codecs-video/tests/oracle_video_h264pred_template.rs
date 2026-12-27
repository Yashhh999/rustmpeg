//! Oracle tests for `libavcodec/h264pred_template.c` (FFmpeg `release/9.1`).
//!
//! # Oracles
//!
//! The H.264 / SVQ3 / RV40 / VP8 intra-prediction kernels are internal DSP
//! building blocks: the `ffmpeg` / `ffprobe` CLI exposes no surface that calls
//! them directly (they are reached only through a full H.264 decoder, which
//! this crate does not yet wire up).  Two oracles are used:
//!
//! 1. **gcc C harness (primary, bit-exact).**  A harness `#include`s the
//!    **verbatim** release/9.1 `libavcodec/h264pred_template.c` five times
//!    (`BIT_DEPTH` 8/9/10/12/14, exactly like `libavcodec/h264pred.c`) with
//!    only `libavutil/avconfig.h` stubbed (`AV_HAVE_BIGENDIAN = 0`,
//!    `AV_HAVE_FAST_UNALIGNED = 1`) and `config.h` empty, built with
//!    `gcc -O2 -fwrapv`.  It emits, for every one of the 71 functions at all
//!    five bit depths, one raw fixture per function (plus all four
//!    `has_topleft`/`has_topright` combinations for the `pred8x8l` family):
//!    the full input buffer, the full output buffer, the top-right border,
//!    the residual block (input and zeroed output) and the byte-offset table
//!    as hex.  The transcript is embedded via [`TRANSCRIPT`] and replayed
//!    case-for-case against the Rust port — the Rust function must reproduce
//!    the C output buffer byte-for-byte (and zero the residual block).
//!
//!    This is the actual FFmpeg C code, so it is a stronger oracle for these
//!    internal kernels than the `ffmpeg` binary could ever be: it is the
//!    ground truth the Rust port is transcribed from.
//!
//! 2. **Real ffmpeg / ffprobe 9.1 (environment check).**  [`system_oracle`]
//!    walks `PATH` for `ffmpeg` / `ffprobe`, skipping any binary whose
//!    `-version` mentions `rustmpeg` (the workspace's own CLI can shadow the
//!    system one), and asserts a real 9.1 is present.  It skips (passes) when
//!    no usable system binary is found.
//!
//! # Regenerating the transcript
//!
//! ```text
//! gcc -O2 -fwrapv -I. -Ilibavutil -Ilibavcodec harness.c -o harness.exe
//! ./harness.exe > h264pred_template_transcript.txt
//! ```
//! The harness source lives in the session scratch directory; the transcript
//! is committed at `tests/h264pred_template_transcript.txt`.
//!
//! # Traps exercised (all reproduced bit-for-bit)
//!
//! * `pred8x16_vertical_add` / `pred8x16_horizontal_add` index the second
//!   half of the sub-blocks with `block_offset[i + 4]` (i = 4..8), i.e. they
//!   read byte-offsets 8..11, NOT 4..7.  The upstream `pred8x8_add` /
//!   `pred16x16_add` use `block_offset[i]`.  The port matches the C exactly.
//! * `pred16x16_127_dc` / `pred16x16_129_dc` / `pred8x8_127_dc` /
//!   `pred8x8_129_dc` exist only for `BIT_DEPTH == 8`.
//! * `pred4x4_horizontal_up` upstream typo `(l2 + 2*l3 + l3 + 2) >> 2`.
//! * `pred16x16_plane_compat` SVQ3 branch `(5*(H/4))/16` (two truncating
//!   divisions) then H/V swap; RV40 `(H + (H>>2)) >> 4`; plain `(5*H+32)>>6`.
//! * `pred8x16_plane` splits the H/V accumulation loop at k = 5.
//! * `pred8x8l_*` double-filters the boundary (low-pass then directional).
//! * The `*_add` kernels truncate to `pixel` after *every* residual add.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::useless_vec
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::h264pred_template::{d8, d9, d10, d12, d14};

/// The gcc-harness transcript: 549 raw fixtures (71 functions x 5 depths,
/// pred8x8l x4 has_topleft/has_topright combos).  See the module docs.
const TRANSCRIPT: &str = include_str!("h264pred_template_transcript.txt");

/// Minimum number of fixtures expected (guards against a truncated transcript).
const MIN_FIXTURES: usize = 500;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn as_u16(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
}

fn as_i16(b: &[u8]) -> Vec<i16> {
    b.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c)).collect()
}

fn as_i32(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
}

/// One parsed `RAW` fixture line.
struct Fixture<'a> {
    depth: u32,
    func: &'a str,
    case: u32,
    stride: isize,
    src: usize,
    bufin: &'a str,
    bufout: &'a str,
    tr: &'a str,
    blkin: &'a str,
    blkout: &'a str,
    bo: &'a str,
}

fn parse_fixture(line: &str) -> Fixture<'_> {
    let f: Vec<&str> = line.split(' ').collect();
    // RAW depth func case npix stride src bufin bufout tr blkin blkout bo
    assert_eq!(f[0], "RAW", "bad fixture line: {line}");
    assert_eq!(f.len(), 13, "bad field count: {line}");
    Fixture {
        depth: f[1].parse().unwrap(),
        func: f[2],
        case: f[3].parse().unwrap(),
        stride: f[5].parse().unwrap(),
        src: f[6].parse().unwrap(),
        bufin: f[7],
        bufout: f[8],
        tr: f[9],
        blkin: f[10],
        blkout: f[11],
        bo: f[12],
    }
}

fn parse_bo(s: &str) -> Vec<i32> {
    if s == "-" {
        Vec::new()
    } else {
        s.split(',').map(|x| x.parse().unwrap()).collect()
    }
}

/// `has_topleft` / `has_topright` for a `pred8x8l` fixture (case = tl*2 + tr).
fn tl_tr(case: u32) -> (i32, i32) {
    (((case % 4) / 2) as i32, (case % 2) as i32)
}

// ---------------------------------------------------------------------------
// replay: 8-bit
// ---------------------------------------------------------------------------

macro_rules! replay_u8 {
    ($mod:ident, $fx:expr, $bad:expr) => {{
        let fx = $fx;
        let tr: Vec<u8> = if fx.tr == "-" { Vec::new() } else { unhex(fx.tr) };
        let mut got = unhex(fx.bufin);
        let want = unhex(fx.bufout);
        let g = &mut got[..];
        let bo = parse_bo(fx.bo);
        match fx.func {
            "pred4x4_vertical" => $mod::pred4x4_vertical(g, fx.src, &tr, fx.stride),
            "pred4x4_horizontal" => $mod::pred4x4_horizontal(g, fx.src, &tr, fx.stride),
            "pred4x4_dc" => $mod::pred4x4_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_left_dc" => $mod::pred4x4_left_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_top_dc" => $mod::pred4x4_top_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_128_dc" => $mod::pred4x4_128_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_down_right" => $mod::pred4x4_down_right(g, fx.src, &tr, fx.stride),
            "pred4x4_down_left" => $mod::pred4x4_down_left(g, fx.src, &tr, fx.stride),
            "pred4x4_vertical_right" => $mod::pred4x4_vertical_right(g, fx.src, &tr, fx.stride),
            "pred4x4_vertical_left" => $mod::pred4x4_vertical_left(g, fx.src, &tr, fx.stride),
            "pred4x4_horizontal_up" => $mod::pred4x4_horizontal_up(g, fx.src, &tr, fx.stride),
            "pred4x4_horizontal_down" => $mod::pred4x4_horizontal_down(g, fx.src, &tr, fx.stride),
            "pred4x4_vertical_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred4x4_vertical_add(g, fx.src, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred4x4_horizontal_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred4x4_horizontal_add(g, fx.src, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred16x16_vertical" => $mod::pred16x16_vertical(g, fx.src, fx.stride),
            "pred16x16_horizontal" => $mod::pred16x16_horizontal(g, fx.src, fx.stride),
            "pred16x16_dc" => $mod::pred16x16_dc(g, fx.src, fx.stride),
            "pred16x16_left_dc" => $mod::pred16x16_left_dc(g, fx.src, fx.stride),
            "pred16x16_top_dc" => $mod::pred16x16_top_dc(g, fx.src, fx.stride),
            "pred16x16_128_dc" => $mod::pred16x16_128_dc(g, fx.src, fx.stride),
            "pred16x16_127_dc" => $mod::pred16x16_127_dc(g, fx.src, fx.stride),
            "pred16x16_129_dc" => $mod::pred16x16_129_dc(g, fx.src, fx.stride),
            "pred16x16_plane" => $mod::pred16x16_plane(g, fx.src, fx.stride),
            "pred16x16_plane_svq3" => $mod::pred16x16_plane_compat(g, fx.src, fx.stride, 1, 0),
            "pred16x16_plane_rv40" => $mod::pred16x16_plane_compat(g, fx.src, fx.stride, 0, 1),
            "pred16x16_vertical_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred16x16_vertical_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred16x16_horizontal_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred16x16_horizontal_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8_vertical" => $mod::pred8x8_vertical(g, fx.src, fx.stride),
            "pred8x8_horizontal" => $mod::pred8x8_horizontal(g, fx.src, fx.stride),
            "pred8x8_128_dc" => $mod::pred8x8_128_dc(g, fx.src, fx.stride),
            "pred8x8_127_dc" => $mod::pred8x8_127_dc(g, fx.src, fx.stride),
            "pred8x8_129_dc" => $mod::pred8x8_129_dc(g, fx.src, fx.stride),
            "pred8x8_left_dc" => $mod::pred8x8_left_dc(g, fx.src, fx.stride),
            "pred8x8_top_dc" => $mod::pred8x8_top_dc(g, fx.src, fx.stride),
            "pred8x8_dc" => $mod::pred8x8_dc(g, fx.src, fx.stride),
            "pred8x8_plane" => $mod::pred8x8_plane(g, fx.src, fx.stride),
            "pred8x8_vertical_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x8_vertical_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8_horizontal_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x8_horizontal_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x16_vertical" => $mod::pred8x16_vertical(g, fx.src, fx.stride),
            "pred8x16_horizontal" => $mod::pred8x16_horizontal(g, fx.src, fx.stride),
            "pred8x16_128_dc" => $mod::pred8x16_128_dc(g, fx.src, fx.stride),
            "pred8x16_left_dc" => $mod::pred8x16_left_dc(g, fx.src, fx.stride),
            "pred8x16_top_dc" => $mod::pred8x16_top_dc(g, fx.src, fx.stride),
            "pred8x16_dc" => $mod::pred8x16_dc(g, fx.src, fx.stride),
            "pred8x16_plane" => $mod::pred8x16_plane(g, fx.src, fx.stride),
            "pred8x16_vertical_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x16_vertical_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x16_horizontal_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x16_horizontal_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_128_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_128_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_left_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_left_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_top_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_top_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_horizontal" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_horizontal(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_vertical(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_down_left" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_down_left(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_down_right" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_down_right(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical_right" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_vertical_right(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_horizontal_down" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_horizontal_down(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical_left" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_vertical_left(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_horizontal_up" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_horizontal_up(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical_filter_add" => {
                let (tl, tr) = tl_tr(fx.case);
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x8l_vertical_filter_add(g, fx.src, &mut blk, tl, tr, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_horizontal_filter_add" => {
                let (tl, tr) = tl_tr(fx.case);
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x8l_horizontal_filter_add(g, fx.src, &mut blk, tl, tr, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_vertical_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x8l_vertical_add(g, fx.src, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_horizontal_add" => {
                let mut blk = as_i16(&unhex(fx.blkin));
                $mod::pred8x8l_horizontal_add(g, fx.src, &mut blk, fx.stride);
                check_blk(&blk, &as_i16(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8_mad_cow_dc_l0t" => $mod::pred8x8_mad_cow_dc_l0t(g, fx.src, fx.stride),
            "pred8x8_mad_cow_dc_0lt" => $mod::pred8x8_mad_cow_dc_0lt(g, fx.src, fx.stride),
            "pred8x8_mad_cow_dc_l00" => $mod::pred8x8_mad_cow_dc_l00(g, fx.src, fx.stride),
            "pred8x8_mad_cow_dc_0l0" => $mod::pred8x8_mad_cow_dc_0l0(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_l0t" => $mod::pred8x16_mad_cow_dc_l0t(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_0lt" => $mod::pred8x16_mad_cow_dc_0lt(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_l00" => $mod::pred8x16_mad_cow_dc_l00(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_0l0" => $mod::pred8x16_mad_cow_dc_0l0(g, fx.src, fx.stride),
            _ => continue,
        }
        if got != want {
            *$bad += 1;
            panic!(
                "pixel mismatch depth=8 func={} case={}: first diff at {:?}",
                fx.func,
                fx.case,
                got.iter().zip(&want).position(|(a, b)| a != b)
            );
        }
    }};
}

// ---------------------------------------------------------------------------
// replay: >8-bit (u16 pixels, i32 dctcoef)
// ---------------------------------------------------------------------------

macro_rules! replay_u16 {
    ($mod:ident, $fx:expr, $bad:expr) => {{
        let fx = $fx;
        let tr: Vec<u16> = if fx.tr == "-" { Vec::new() } else { as_u16(&unhex(fx.tr)) };
        let mut got = as_u16(&unhex(fx.bufin));
        let want = as_u16(&unhex(fx.bufout));
        let g = &mut got[..];
        let bo = parse_bo(fx.bo);
        match fx.func {
            "pred4x4_vertical" => $mod::pred4x4_vertical(g, fx.src, &tr, fx.stride),
            "pred4x4_horizontal" => $mod::pred4x4_horizontal(g, fx.src, &tr, fx.stride),
            "pred4x4_dc" => $mod::pred4x4_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_left_dc" => $mod::pred4x4_left_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_top_dc" => $mod::pred4x4_top_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_128_dc" => $mod::pred4x4_128_dc(g, fx.src, &tr, fx.stride),
            "pred4x4_down_right" => $mod::pred4x4_down_right(g, fx.src, &tr, fx.stride),
            "pred4x4_down_left" => $mod::pred4x4_down_left(g, fx.src, &tr, fx.stride),
            "pred4x4_vertical_right" => $mod::pred4x4_vertical_right(g, fx.src, &tr, fx.stride),
            "pred4x4_vertical_left" => $mod::pred4x4_vertical_left(g, fx.src, &tr, fx.stride),
            "pred4x4_horizontal_up" => $mod::pred4x4_horizontal_up(g, fx.src, &tr, fx.stride),
            "pred4x4_horizontal_down" => $mod::pred4x4_horizontal_down(g, fx.src, &tr, fx.stride),
            "pred4x4_vertical_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred4x4_vertical_add(g, fx.src, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred4x4_horizontal_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred4x4_horizontal_add(g, fx.src, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred16x16_vertical" => $mod::pred16x16_vertical(g, fx.src, fx.stride),
            "pred16x16_horizontal" => $mod::pred16x16_horizontal(g, fx.src, fx.stride),
            "pred16x16_dc" => $mod::pred16x16_dc(g, fx.src, fx.stride),
            "pred16x16_left_dc" => $mod::pred16x16_left_dc(g, fx.src, fx.stride),
            "pred16x16_top_dc" => $mod::pred16x16_top_dc(g, fx.src, fx.stride),
            "pred16x16_128_dc" => $mod::pred16x16_128_dc(g, fx.src, fx.stride),
            "pred16x16_plane" => $mod::pred16x16_plane(g, fx.src, fx.stride),
            "pred16x16_plane_svq3" => $mod::pred16x16_plane_compat(g, fx.src, fx.stride, 1, 0),
            "pred16x16_plane_rv40" => $mod::pred16x16_plane_compat(g, fx.src, fx.stride, 0, 1),
            "pred16x16_vertical_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred16x16_vertical_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred16x16_horizontal_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred16x16_horizontal_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8_vertical" => $mod::pred8x8_vertical(g, fx.src, fx.stride),
            "pred8x8_horizontal" => $mod::pred8x8_horizontal(g, fx.src, fx.stride),
            "pred8x8_128_dc" => $mod::pred8x8_128_dc(g, fx.src, fx.stride),
            "pred8x8_left_dc" => $mod::pred8x8_left_dc(g, fx.src, fx.stride),
            "pred8x8_top_dc" => $mod::pred8x8_top_dc(g, fx.src, fx.stride),
            "pred8x8_dc" => $mod::pred8x8_dc(g, fx.src, fx.stride),
            "pred8x8_plane" => $mod::pred8x8_plane(g, fx.src, fx.stride),
            "pred8x8_vertical_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x8_vertical_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8_horizontal_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x8_horizontal_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x16_vertical" => $mod::pred8x16_vertical(g, fx.src, fx.stride),
            "pred8x16_horizontal" => $mod::pred8x16_horizontal(g, fx.src, fx.stride),
            "pred8x16_128_dc" => $mod::pred8x16_128_dc(g, fx.src, fx.stride),
            "pred8x16_left_dc" => $mod::pred8x16_left_dc(g, fx.src, fx.stride),
            "pred8x16_top_dc" => $mod::pred8x16_top_dc(g, fx.src, fx.stride),
            "pred8x16_dc" => $mod::pred8x16_dc(g, fx.src, fx.stride),
            "pred8x16_plane" => $mod::pred8x16_plane(g, fx.src, fx.stride),
            "pred8x16_vertical_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x16_vertical_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x16_horizontal_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x16_horizontal_add(g, fx.src, &bo, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_128_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_128_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_left_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_left_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_top_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_top_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_dc" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_dc(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_horizontal" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_horizontal(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_vertical(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_down_left" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_down_left(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_down_right" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_down_right(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical_right" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_vertical_right(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_horizontal_down" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_horizontal_down(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical_left" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_vertical_left(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_horizontal_up" => { let (tl, tr) = tl_tr(fx.case); $mod::pred8x8l_horizontal_up(g, fx.src, tl, tr, fx.stride) }
            "pred8x8l_vertical_filter_add" => {
                let (tl, tr) = tl_tr(fx.case);
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x8l_vertical_filter_add(g, fx.src, &mut blk, tl, tr, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_horizontal_filter_add" => {
                let (tl, tr) = tl_tr(fx.case);
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x8l_horizontal_filter_add(g, fx.src, &mut blk, tl, tr, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_vertical_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x8l_vertical_add(g, fx.src, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8l_horizontal_add" => {
                let mut blk = as_i32(&unhex(fx.blkin));
                $mod::pred8x8l_horizontal_add(g, fx.src, &mut blk, fx.stride);
                check_blk32(&blk, &as_i32(&unhex(fx.blkout)), &fx, $bad);
            }
            "pred8x8_mad_cow_dc_l0t" => $mod::pred8x8_mad_cow_dc_l0t(g, fx.src, fx.stride),
            "pred8x8_mad_cow_dc_0lt" => $mod::pred8x8_mad_cow_dc_0lt(g, fx.src, fx.stride),
            "pred8x8_mad_cow_dc_l00" => $mod::pred8x8_mad_cow_dc_l00(g, fx.src, fx.stride),
            "pred8x8_mad_cow_dc_0l0" => $mod::pred8x8_mad_cow_dc_0l0(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_l0t" => $mod::pred8x16_mad_cow_dc_l0t(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_0lt" => $mod::pred8x16_mad_cow_dc_0lt(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_l00" => $mod::pred8x16_mad_cow_dc_l00(g, fx.src, fx.stride),
            "pred8x16_mad_cow_dc_0l0" => $mod::pred8x16_mad_cow_dc_0l0(g, fx.src, fx.stride),
            _ => continue,
        }
        if got != want {
            *$bad += 1;
            panic!(
                "pixel mismatch depth={} func={} case={}: first diff at {:?}",
                fx.depth,
                fx.func,
                fx.case,
                got.iter().zip(&want).position(|(a, b)| a != b)
            );
        }
    }};
}

fn check_blk(blk: &[i16], want: &[i16], fx: &Fixture<'_>, bad: &mut usize) {
    if blk != want {
        *bad += 1;
        panic!(
            "residual block not zeroed: depth=8 func={} case={} ({} nonzero)",
            fx.func,
            fx.case,
            blk.iter().filter(|&&v| v != 0).count()
        );
    }
}

fn check_blk32(blk: &[i32], want: &[i32], fx: &Fixture<'_>, bad: &mut usize) {
    if blk != want {
        *bad += 1;
        panic!(
            "residual block not zeroed: depth={} func={} case={} ({} nonzero)",
            fx.depth,
            fx.func,
            fx.case,
            blk.iter().filter(|&&v| v != 0).count()
        );
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// Replay every gcc-harness fixture against the Rust port.
#[test]
fn replay_fixtures() {
    let total = TRANSCRIPT.lines().filter(|l| l.starts_with("RAW ")).count();
    let mut n = 0;
    let mut bad = 0;
    for line in TRANSCRIPT.lines() {
        if !line.starts_with("RAW ") {
            continue;
        }
        let fx = parse_fixture(line);
        match fx.depth {
            8 => replay_u8!(d8, fx, &mut bad),
            9 => replay_u16!(d9, fx, &mut bad),
            10 => replay_u16!(d10, fx, &mut bad),
            12 => replay_u16!(d12, fx, &mut bad),
            14 => replay_u16!(d14, fx, &mut bad),
            _ => panic!("unknown depth {}", fx.depth),
        }
        n += 1;
    }
    // Every RAW line must be dispatched (an unhandled func name would `continue`
    // in the replay macros and leave n < total).
    assert_eq!(n, total, "replayed {n} of {total} fixtures");
    assert!(n >= MIN_FIXTURES, "only {n} fixtures replayed");
    assert_eq!(bad, 0, "{bad} fixture mismatches");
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

/// Environment oracle: a real ffmpeg/ffprobe 9.1 must be discoverable.
/// Skips (passes) when absent.  These internal kernels have no CLI surface,
/// so this is a presence/version check; the bit-exact oracle is the gcc
/// verbatim-C harness ([`replay_fixtures`]).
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
    assert!(dec.contains(" h264 "), "h264 decoder missing:\n{dec}");
    if let Some(ffprobe) = find_bin("ffprobe") {
        let pv = bin_version(&ffprobe);
        eprintln!("system_oracle: ffprobe {}", pv.lines().next().unwrap_or(""));
        assert!(pv.contains("9.1"), "ffprobe not 9.1: {pv}");
    }
}
