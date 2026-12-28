//! Oracle differential for [`rustmpeg_filter::colorspace`] — the
//! `libavfilter/colorspace.c` helpers (FFmpeg `release/9.1`).
//!
//! The fixtures were produced by compiling the *verbatim* upstream
//! `colorspace.c` (see `tests/oracle_filter_colorspace/harness.c`) with
//!
//! ```text
//! gcc -O2 -fwrapv -ffp-contract=off \
//!     -I/home/vscode/ffmpeg9-inst/include -I. \
//!     -o harness harness.c colorspace.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lz -latomic -pthread
//! ```
//!
//! against the FFmpeg 9.1 static libavutil, then dumping deterministic
//! inputs and outputs.  The hex blob is the harness' stdout; each case is
//! three lines (`CASE <kind> <name>`, `IN <hex>`, `OUT <hex>`).  This test
//! decodes the blob, reconstructs the inputs, runs the Rust port and
//! compares the raw result bytes — bit-exact, including NaN payloads and
//! the sign of hardware NaNs.
//!
//! Kinds and wire formats (all integers/f64 native little-endian):
//!
//! * `inv`     in: 9 f64 (3x3 row-major)       out: 9 f64
//! * `mul`     in: 18 f64 (src1, src2)         out: 9 f64
//! * `mulvec`  in: 12 f64 (vec[3], mat[3][3])  out: 3 f64
//! * `rgb2xyz` in: 8 AVRational                out: 9 f64
//! * `rgb2yuv` in: 3 AVRational                out: 9 f64
//! * `peak`    in: i32 trc, u32 nb_sd, then nb_sd * (i32 type, u32 len,
//!             bytes)                          out: 8 bytes (f64)
//! * `update`  in: peak input followed by f64  out: u32 nb_sd, then
//!             nb_sd * (i32 type, u32 len, bytes)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use rustmpeg_filter::colorspace::{
    ff_determine_signal_peak, ff_fill_rgb2xyz_table, ff_fill_rgb2yuv_table, ff_matrix_invert_3x3,
    ff_matrix_mul_3x3, ff_matrix_mul_3x3_vec, ff_update_hdr_metadata,
};
use rustmpeg_util::csp::{AVLumaCoefficients, AVPrimaryCoefficients, AVWhitepointCoefficients};
use rustmpeg_util::{AVBuffer, AVFrame, AVFrameSideData, AVRational};

const FIXTURE: &str = include_str!("fixtures/oracle_filter_colorspace.hex");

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

// --------------------------------------------------------------- fixture IO

struct Case {
    kind: String,
    name: String,
    input: Vec<u8>,
    output: Vec<u8>,
}

fn parse_fixture() -> Vec<Case> {
    let text = String::from_utf8(unhex(FIXTURE)).expect("fixture decodes as UTF-8");
    let mut cases = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let mut it = line.split(' ');
        assert_eq!(it.next(), Some("CASE"), "bad case line {line:?}");
        let kind = it.next().expect("case kind").to_string();
        let name = it.next().expect("case name").to_string();
        assert!(it.next().is_none(), "trailing case data in {line:?}");
        let in_line = lines.next().expect("IN line");
        let out_line = lines.next().expect("OUT line");
        assert!(in_line.starts_with("IN "), "bad IN line {in_line:?}");
        assert!(out_line.starts_with("OUT "), "bad OUT line {out_line:?}");
        cases.push(Case {
            kind,
            name,
            input: unhex(&in_line[3..]),
            output: unhex(&out_line[4..]),
        });
    }
    cases
}

// ------------------------------------------------------------- byte readers

fn rd_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(b[off..off + 4].try_into().expect("4 bytes"))
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().expect("4 bytes"))
}

fn rd_f64(b: &[u8], off: usize) -> f64 {
    f64::from_bits(u64::from_le_bytes(
        b[off..off + 8].try_into().expect("8 bytes"),
    ))
}

fn rd_q(b: &[u8], off: usize) -> AVRational {
    AVRational::new(rd_i32(b, off), rd_i32(b, off + 4))
}

fn wr_f64(v: f64, out: &mut Vec<u8>) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn wr_i32(v: i32, out: &mut Vec<u8>) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn wr_u32(v: u32, out: &mut Vec<u8>) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Reconstruct an `AVFrame` from the `peak`/`update` input prefix.
/// Returns the frame and the byte offset just past the side data.
fn frame_from_input(input: &[u8]) -> (AVFrame, usize) {
    let trc = rd_i32(input, 0);
    let nb = rd_u32(input, 4) as usize;
    let mut frame = AVFrame::new();
    frame.color_trc = trc;
    let mut off = 8;
    for _ in 0..nb {
        let type_ = rd_i32(input, off);
        off += 4;
        let len = rd_u32(input, off) as usize;
        off += 4;
        let payload = &input[off..off + len];
        off += len;
        frame.side_data.push(AVFrameSideData {
            type_,
            buf: AVBuffer::from_bytes(payload),
            metadata: None,
        });
    }
    (frame, off)
}

// ------------------------------------------------------------------- tests

#[test]
fn fixture_is_populated() {
    let cases = parse_fixture();
    assert!(cases.len() > 100, "fixture has {} cases", cases.len());
    for kind in [
        "inv", "mul", "mulvec", "rgb2xyz", "rgb2yuv", "peak", "update",
    ] {
        assert!(
            cases.iter().any(|c| c.kind == kind),
            "fixture has no {kind} case"
        );
    }
}

#[test]
fn matrix_invert_matches_c() {
    for c in parse_fixture() {
        if c.kind != "inv" {
            continue;
        }
        assert_eq!(c.input.len(), 72, "{}: input length", c.name);
        let mut m = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = rd_f64(&c.input, (i * 3 + j) * 8);
            }
        }
        let mut out = [[0.0f64; 3]; 3];
        ff_matrix_invert_3x3(&m, &mut out);
        let mut got = Vec::with_capacity(72);
        for i in 0..3 {
            for j in 0..3 {
                wr_f64(out[i][j], &mut got);
            }
        }
        assert_eq!(got, c.output, "inv {}: mismatch", c.name);
    }
}

#[test]
fn matrix_mul_matches_c() {
    for c in parse_fixture() {
        if c.kind != "mul" {
            continue;
        }
        assert_eq!(c.input.len(), 144, "{}: input length", c.name);
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = rd_f64(&c.input, (i * 3 + j) * 8);
                b[i][j] = rd_f64(&c.input, 72 + (i * 3 + j) * 8);
            }
        }
        let mut dst = [[0.0f64; 3]; 3];
        ff_matrix_mul_3x3(&mut dst, &a, &b);
        let mut got = Vec::with_capacity(72);
        for i in 0..3 {
            for j in 0..3 {
                wr_f64(dst[i][j], &mut got);
            }
        }
        assert_eq!(got, c.output, "mul {}: mismatch", c.name);
    }
}

#[test]
fn matrix_mul_vec_matches_c() {
    for c in parse_fixture() {
        if c.kind != "mulvec" {
            continue;
        }
        assert_eq!(c.input.len(), 96, "{}: input length", c.name);
        let mut vec = [0.0f64; 3];
        let mut mat = [[0.0f64; 3]; 3];
        for i in 0..3 {
            vec[i] = rd_f64(&c.input, i * 8);
        }
        for i in 0..3 {
            for j in 0..3 {
                mat[i][j] = rd_f64(&c.input, 24 + (i * 3 + j) * 8);
            }
        }
        let mut dst = [0.0f64; 3];
        ff_matrix_mul_3x3_vec(&mut dst, &vec, &mat);
        let mut got = Vec::with_capacity(24);
        for v in dst {
            wr_f64(v, &mut got);
        }
        assert_eq!(got, c.output, "mulvec {}: mismatch", c.name);
    }
}

#[test]
fn rgb2xyz_matches_c() {
    for c in parse_fixture() {
        if c.kind != "rgb2xyz" {
            continue;
        }
        assert_eq!(c.input.len(), 64, "{}: input length", c.name);
        let q: Vec<AVRational> = (0..8).map(|i| rd_q(&c.input, i * 8)).collect();
        let mut prim = AVPrimaryCoefficients::default();
        prim.r.x = q[0];
        prim.r.y = q[1];
        prim.g.x = q[2];
        prim.g.y = q[3];
        prim.b.x = q[4];
        prim.b.y = q[5];
        let wp = AVWhitepointCoefficients { x: q[6], y: q[7] };
        let mut out = [[0.0f64; 3]; 3];
        ff_fill_rgb2xyz_table(&prim, &wp, &mut out);
        let mut got = Vec::with_capacity(72);
        for i in 0..3 {
            for j in 0..3 {
                wr_f64(out[i][j], &mut got);
            }
        }
        assert_eq!(got, c.output, "rgb2xyz {}: mismatch", c.name);
    }
}

#[test]
fn rgb2yuv_matches_c() {
    for c in parse_fixture() {
        if c.kind != "rgb2yuv" {
            continue;
        }
        assert_eq!(c.input.len(), 24, "{}: input length", c.name);
        let coeffs = AVLumaCoefficients {
            cr: rd_q(&c.input, 0),
            cg: rd_q(&c.input, 8),
            cb: rd_q(&c.input, 16),
        };
        let mut out = [[0.0f64; 3]; 3];
        ff_fill_rgb2yuv_table(&coeffs, &mut out);
        let mut got = Vec::with_capacity(72);
        for i in 0..3 {
            for j in 0..3 {
                wr_f64(out[i][j], &mut got);
            }
        }
        assert_eq!(got, c.output, "rgb2yuv {}: mismatch", c.name);
    }
}

#[test]
fn signal_peak_matches_c() {
    for c in parse_fixture() {
        if c.kind != "peak" {
            continue;
        }
        let (frame, off) = frame_from_input(&c.input);
        assert_eq!(off, c.input.len(), "peak {}: input length", c.name);
        let peak = ff_determine_signal_peak(&frame);
        let mut got = Vec::with_capacity(8);
        wr_f64(peak, &mut got);
        assert_eq!(got, c.output, "peak {}: mismatch", c.name);
    }
}

#[test]
fn update_hdr_metadata_matches_c() {
    for c in parse_fixture() {
        if c.kind != "update" {
            continue;
        }
        let (mut frame, off) = frame_from_input(&c.input);
        assert_eq!(off + 8, c.input.len(), "update {}: input length", c.name);
        let peak = rd_f64(&c.input, off);
        ff_update_hdr_metadata(&mut frame, peak);
        let mut got = Vec::new();
        wr_u32(frame.side_data.len() as u32, &mut got);
        for sd in &frame.side_data {
            wr_i32(sd.type_, &mut got);
            wr_u32(sd.size() as u32, &mut got);
            got.extend_from_slice(sd.data());
        }
        assert_eq!(got, c.output, "update {}: mismatch", c.name);
    }
}
