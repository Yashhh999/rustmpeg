//! Oracle differential for [`rustmpeg_filter::lswsutils`] — the
//! `libavfilter/lswsutils.c` helpers (FFmpeg `release/9.1`).
//!
//! # Oracle
//!
//! The fixture (`fixtures/oracle_filter_lswsutils.hex`) is the stdout of a
//! gcc-compiled (`-O2 -fwrapv`) C harness that compiles the **verbatim**
//! release/9.1 `libavfilter/lswsutils.c` against the static FFmpeg 9.1
//! build at `/home/vscode/ffmpeg9-inst` (libswscale + libavutil,
//! `--disable-asm` so the pure-C scaler runs) and drives
//! `ff_scale_image()` over 353 deterministic cases:
//!
//! ```text
//! gcc -O2 -fwrapv -Wall -Wextra -I. \
//!     -I/home/vscode/ffmpeg9-inst/include \
//!     -o harness harness.c lswsutils.c \
//!     /home/vscode/ffmpeg9-inst/lib/libswscale.a \
//!     /home/vscode/ffmpeg9-inst/lib/libavutil.a \
//!     -lm -lz -latomic -pthread
//! ./harness > transcript.txt
//! ```
//!
//! The harness lives in `tests/oracle_filter_lswsutils/` (`harness.c`,
//! verbatim `lswsutils.c` + `lswsutils.h`, `gen_cases.py`, `README.md`);
//! see its `README.md` for regeneration.  The case matrix is generated from
//! the rustmpeg-swscale crate's byte-exact-verified fixture manifest
//! (`crates/rustmpeg-swscale/tests/convert/manifest.txt`), so every
//! success case is a conversion the Rust scaler already reproduces
//! bit-exactly, over the manifest's verified shapes (64x48->64x48,
//! 64x48->37x23, 64x48->80x60, 37x23->80x60, 65x49->65x49) plus
//! tiny/extreme shapes (1x1, 7x5, 2x2->3x3, 17x1->1x17).
//!
//! # Wire format
//!
//! One record per case (all integers decimal, hex lowercase):
//!
//! ```text
//! CASE <idx> <src_fmt_name> <dst_fmt_name> <src_w> <src_h> <dst_w> <dst_h> <pattern> <neg>
//! SRCHASH <u64>         FNV-1a 64 of the concatenated source plane bytes
//! RET <ret>             ff_scale_image() return value
//! DSTLS <ls0> <ls1> <ls2> <ls3>
//! DST <hex>             visible destination bytes: per plane, row by row,
//!                       av_image_get_linesize(fmt,w,plane) bytes per row
//! ```
//!
//! `neg` = 1 marks a negative-stride (vertically flipped) source: the
//! harness fills and hashes the plane buffers normally, then advances each
//! plane pointer to its top row and negates the linesize before calling
//! `ff_scale_image()`; the Rust replay passes the same buffers with
//! negated linesizes.
//!
//! The source image is *not* dumped: it is regenerated in Rust from the
//! case parameters (the harness resets its LCG per case and allocates the
//! source with `av_image_alloc(..., align=32)`); `SRCHASH` proves the
//! regeneration is byte-identical, which also exercises the Rust
//! `av_image_alloc()` layout port.  Seven fill patterns are used (LCG
//! noise, gradient, checker, zero, 0xFF, visible-ramp + 0xA5 padding
//! poison, and a float-friendly fill — float32 samples in [0, 1) — for
//! float sources: garbage float bit patterns would exercise NaN/Inf
//! handling that differs between C's `lrintf` and the scaler crate's
//! saturating cast, which is not this port's concern).
//!
//! Coverage: 341 success cases (same-format copies, format conversions,
//! up/down/odd/tiny scaling, 10/12/16-bit, semi-planar, packed YUV,
//! palette, float planar RGB/gray, alpha) and 12 error cases (zero and
//! negative dimensions, hwaccel VAAPI in/out, half-float planar RGB
//! output) which all return `AVERROR(EINVAL)` = -22.  Scaled paletted
//! sources are absent: the scaler crate only implements the *unscaled*
//! palette wrappers (the general graph has no palette reader), while C
//! scales them via `pal_yuv`/`pal_rgb`.
//!
//! # Deviations covered Rust-side
//!
//! * `AV_PIX_FMT_NONE`: upstream 9.1 *aborts* inside `sws_getContext`
//!   (`isYUV` -> `av_assert0(desc)`); the Rust port returns -22 instead
//!   ([`none_format_returns_einval`]).
//! * Negative linesizes: normalized to a tight positive-stride buffer;
//!   verified against C by the `neg` cases in the fixture (the harness
//!   flips the plane pointers) and by flip-invariance
//!   ([`negative_linesize_matches_flipped`]).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::unnecessary_wraps
)]

use rustmpeg_filter::lswsutils::{av_image_alloc, ff_scale_image, ImageBuf};
use rustmpeg_util::imgutils;
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::{av_pix_fmt_from_name, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_NONE};

const FIXTURE: &str = include_str!("fixtures/oracle_filter_lswsutils.hex");

/// FNV-1a 64 (the harness' `SRCHASH`).
const FNV_OFFSET: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;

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

// ------------------------------------------------------------------ cases

struct Case {
    idx: u32,
    src_name: String,
    dst_name: String,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    pattern: i32,
    neg: bool,
    srchash: u64,
    ret: i32,
    dstls: [i32; 4],
    dst: Vec<u8>,
}

fn parse_fixture() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut lines = FIXTURE.lines();
    while let Some(line) = lines.next() {
        let Some(rest) = line.strip_prefix("CASE ") else {
            panic!("expected CASE line, got: {line}");
        };
        let f: Vec<&str> = rest.split_whitespace().collect();
        assert_eq!(f.len(), 9, "bad CASE line: {line}");
        let srchash = lines
            .next()
            .expect("SRCHASH")
            .strip_prefix("SRCHASH ")
            .expect("SRCHASH prefix")
            .parse::<u64>()
            .expect("SRCHASH number");
        let ret = lines
            .next()
            .expect("RET")
            .strip_prefix("RET ")
            .expect("RET prefix")
            .parse::<i32>()
            .expect("RET number");
        let dstls_line = lines.next().expect("DSTLS");
        let dstls_f: Vec<i32> = dstls_line
            .strip_prefix("DSTLS ")
            .expect("DSTLS prefix")
            .split_whitespace()
            .map(|x| x.parse().expect("DSTLS number"))
            .collect();
        assert_eq!(dstls_f.len(), 4, "bad DSTLS line: {dstls_line}");
        let dst_line = lines.next().expect("DST");
        let dst_hex = dst_line.strip_prefix("DST").expect("DST prefix").trim();
        cases.push(Case {
            idx: f[0].parse().expect("idx"),
            src_name: f[1].to_string(),
            dst_name: f[2].to_string(),
            src_w: f[3].parse().expect("src_w"),
            src_h: f[4].parse().expect("src_h"),
            dst_w: f[5].parse().expect("dst_w"),
            dst_h: f[6].parse().expect("dst_h"),
            pattern: f[7].parse().expect("pattern"),
            neg: f[8].parse::<i32>().expect("neg") != 0,
            srchash,
            ret,
            dstls: [dstls_f[0], dstls_f[1], dstls_f[2], dstls_f[3]],
            dst: unhex(dst_hex),
        });
    }
    cases
}

// ------------------------------------------------------- source regeneration

/// The harness' per-case LCG (`rnd()` in harness.c).
struct Rng(u32);

impl Rng {
    fn seeded(idx: u32) -> Self {
        Self(0x1234_5678u32 ^ idx.wrapping_mul(2654435761))
    }
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
}

fn fnv1a(data: &[u8], mut h: u64) -> u64 {
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// `plane_height()` from harness.c.
fn plane_height(desc: Option<&PixDesc>, h: i32, p: usize) -> usize {
    let s = match desc {
        Some(d) if p == 1 || p == 2 => d.log2_chroma_h,
        _ => 0,
    };
    let h = i64::from(h);
    if s == 0 {
        h as usize
    } else {
        ((h + (1 << s) - 1) >> s) as usize
    }
}

/// `fill_plane()` from harness.c: fill the whole plane buffer
/// (linesize * height bytes) deterministically.
fn fill_plane(
    buf: &mut [u8],
    linesize: usize,
    height: usize,
    pattern: i32,
    plane: usize,
    w: i32,
    rng: &mut Rng,
) {
    let n = buf.len();
    match pattern {
        0 => {
            for b in buf.iter_mut().take(n) {
                *b = rng.next() as u8;
            }
        }
        1 => {
            for y in 0..height {
                for x in 0..linesize {
                    buf[y * linesize + x] = (x * 7 + y * 13 + plane * 31) as u8;
                }
            }
        }
        2 => {
            for y in 0..height {
                for x in 0..linesize {
                    buf[y * linesize + x] = if (x + y) & 1 != 0 { 0xFF } else { 0x00 };
                }
            }
        }
        3 => buf.fill(0),
        4 => buf.fill(0xFF),
        5 => {
            let w = w.max(0) as usize;
            for y in 0..height {
                for x in 0..w.min(linesize) {
                    buf[y * linesize + x] = (x * 255 / if w > 1 { w - 1 } else { 1 }) as u8;
                }
                for x in w.min(linesize)..linesize {
                    buf[y * linesize + x] = 0xA5;
                }
            }
        }
        6 => {
            // float-friendly: float32 samples in [0, 1)
            for i in 0..buf.len() / 4 {
                let r = rng.next();
                let f = ((r >> 8) as f32) * (1.0f32 / 16777216.0f32);
                buf[4 * i..4 * i + 4].copy_from_slice(&f.to_ne_bytes());
            }
        }
        _ => {
            for (i, b) in buf.iter_mut().enumerate().take(n) {
                *b = (i * 11 + 3) as u8;
            }
        }
    }
}

/// Regenerate the harness' source image: `av_image_alloc(..., 32)` +
/// per-case-seeded fill.  hwaccel formats (where `av_image_alloc` refuses)
/// get the harness' dummy planes (one 0x5A block, linesize 64).
fn regen_source(
    idx: u32,
    src_fmt: i32,
    src_w: i32,
    src_h: i32,
    pattern: i32,
) -> ([Vec<u8>; 4], [i32; 4]) {
    let mut data: [Vec<u8>; 4] = Default::default();
    let mut linesize = [0i32; 4];
    if src_fmt != AV_PIX_FMT_NONE && src_w > 0 && src_h > 0 {
        if let Ok(mut img) = av_image_alloc(src_w, src_h, src_fmt, 32) {
            linesize = img.linesize;
            let desc = av_pix_fmt_desc_get(src_fmt);
            let is_pal = desc.is_some_and(|d| d.flags & AV_PIX_FMT_FLAG_PALETTE != 0);
            let mut rng = Rng::seeded(idx);
            for p in 0..4 {
                if img.data[p].is_empty() {
                    continue;
                }
                if is_pal && p == 1 {
                    // palette blob: linesize is 0 but the plane is 1024 bytes
                    fill_plane(&mut img.data[p], 256 * 4, 1, pattern, p, 256 * 4, &mut rng);
                } else {
                    let ph = plane_height(desc, src_h, p);
                    fill_plane(&mut img.data[p], linesize[p] as usize, ph, pattern, p, src_w, &mut rng);
                }
            }
            return (img.data, linesize);
        }
        for p in 0..4 {
            data[p] = vec![0x5Au8; 64 * 64];
            linesize[p] = 64;
        }
    }
    (data, linesize)
}

/// The harness' `SRCHASH` loop: FNV-1a over `linesize[p] * plane_height`
/// bytes of every present plane, in plane order (the PAL8 palette plane
/// hashes its whole 1024 bytes).
fn srchash(data: &[Vec<u8>; 4], linesize: [i32; 4], src_fmt: i32, src_h: i32) -> u64 {
    let desc = av_pix_fmt_desc_get(src_fmt);
    let is_pal = desc.is_some_and(|d| d.flags & AV_PIX_FMT_FLAG_PALETTE != 0);
    let mut h = FNV_OFFSET;
    for p in 0..4 {
        if data[p].is_empty() {
            continue;
        }
        let n = if is_pal && p == 1 {
            256 * 4
        } else {
            let ph = plane_height(desc, src_h, p);
            (linesize[p] as usize) * ph
        };
        let n = n.min(data[p].len());
        h = fnv1a(&data[p][..n], h);
    }
    h
}

/// The harness' `DST` dump: visible destination bytes, per plane row by
/// row (`av_image_get_linesize` bytes per row; PAL8 plane 1 is the whole
/// 1024-byte palette).
fn visible_dst(dst_fmt: i32, dst_w: i32, dst_h: i32, img: &ImageBuf) -> Vec<u8> {
    let desc = av_pix_fmt_desc_get(dst_fmt);
    let mut out = Vec::new();
    for p in 0..4 {
        if img.data[p].is_empty() {
            continue;
        }
        let ph = plane_height(desc, dst_h, p);
        let row = imgutils::av_image_get_linesize(dst_fmt, dst_w, p)
            .map(|r| r.max(0) as usize)
            .unwrap_or(0);
        if desc.is_some_and(|d| d.flags & AV_PIX_FMT_FLAG_PALETTE != 0) && p == 1 {
            out.extend_from_slice(&img.data[p]);
        } else {
            let ls = img.linesize[p] as usize;
            for y in 0..ph {
                out.extend_from_slice(&img.data[p][y * ls..y * ls + row]);
            }
        }
    }
    out
}

// ------------------------------------------------------------------ tests

#[test]
fn oracle_ff_scale_image() {
    let cases = parse_fixture();
    assert_eq!(cases.len(), 353, "fixture case count");
    let mut failures = Vec::new();
    for c in &cases {
        let src_fmt = av_pix_fmt_from_name(&c.src_name)
            .unwrap_or_else(|| panic!("case {}: unknown src fmt {}", c.idx, c.src_name));
        let dst_fmt = av_pix_fmt_from_name(&c.dst_name)
            .unwrap_or_else(|| panic!("case {}: unknown dst fmt {}", c.idx, c.dst_name));

        let (src_data, src_linesize) = regen_source(c.idx, src_fmt, c.src_w, c.src_h, c.pattern);
        let hash = srchash(&src_data, src_linesize, src_fmt, c.src_h);
        if hash != c.srchash {
            failures.push(format!(
                "case {} ({}->{} {}x{}->{}x{} pat{}): srchash got {hash} want {}",
                c.idx, c.src_name, c.dst_name, c.src_w, c.src_h, c.dst_w, c.dst_h,
                c.pattern, c.srchash
            ));
            continue;
        }

        let src_slices: [&[u8]; 4] = [
            &src_data[0], &src_data[1], &src_data[2], &src_data[3],
        ];
        // Negative-stride cases: the harness flips the plane pointers and
        // negates the linesizes after filling/hashing; the Rust port
        // normalizes the same buffers with negated linesizes.
        let mut replay_linesize = src_linesize;
        if c.neg {
            for ls in replay_linesize.iter_mut() {
                *ls = -*ls;
            }
        }
        let got = ff_scale_image(
            c.dst_w, c.dst_h, dst_fmt, src_slices, replay_linesize, c.src_w, c.src_h,
            src_fmt, None,
        );
        match (got, c.ret) {
            (Err(e), want) => {
                if e != want {
                    failures.push(format!(
                        "case {} ({}->{}): ret got Err({e}) want {want}",
                        c.idx, c.src_name, c.dst_name
                    ));
                }
            }
            (Ok(img), want) => {
                if want != 0 {
                    failures.push(format!(
                        "case {} ({}->{}): ret got Ok want Err({want})",
                        c.idx, c.src_name, c.dst_name
                    ));
                    continue;
                }
                if img.linesize != c.dstls {
                    failures.push(format!(
                        "case {} ({}->{}): dstls got {:?} want {:?}",
                        c.idx, c.src_name, c.dst_name, img.linesize, c.dstls
                    ));
                }
                let got_bytes = visible_dst(dst_fmt, c.dst_w, c.dst_h, &img);
                if got_bytes != c.dst {
                    let first = got_bytes
                        .iter()
                        .zip(c.dst.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(got_bytes.len().min(c.dst.len()));
                    let lo = first.saturating_sub(4);
                    let hi = (first + 4).min(got_bytes.len().max(c.dst.len()));
                    failures.push(format!(
                        "case {} ({}->{} {}x{}->{}x{} pat{}): {} differing bytes, first at {first}: got {:?} want {:?} (len got {} want {})",
                        c.idx, c.src_name, c.dst_name, c.src_w, c.src_h, c.dst_w, c.dst_h,
                        c.pattern,
                        got_bytes.iter().zip(c.dst.iter()).filter(|(a, b)| a != b).count(),
                        &got_bytes[lo..hi.min(got_bytes.len())],
                        &c.dst[lo..hi.min(c.dst.len())],
                        got_bytes.len(), c.dst.len()
                    ));
                }
            }
        }
    }
    if !failures.is_empty() {
        panic!(
            "{} of {} cases differ from the C oracle:\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }
}

/// Upstream 9.1 *aborts* (av_assert0) inside sws_getContext for a format
/// without a descriptor; the Rust port returns AVERROR(EINVAL) instead.
#[test]
fn none_format_returns_einval() {
    let empty: [&[u8]; 4] = [&[], &[], &[], &[]];
    let zero = [0i32; 4];
    // AV_PIX_FMT_NONE as source.
    let r = ff_scale_image(64, 48, 0, empty, zero, 64, 48, AV_PIX_FMT_NONE, None);
    assert_eq!(r, Err(-22));
    // AV_PIX_FMT_NONE as destination.
    let yuv = av_image_alloc(64, 48, 0, 32).expect("yuv420p alloc");
    let src_slices: [&[u8]; 4] = [&yuv.data[0], &yuv.data[1], &yuv.data[2], &yuv.data[3]];
    let r = ff_scale_image(64, 48, AV_PIX_FMT_NONE, src_slices, yuv.linesize, 64, 48, 0, None);
    assert_eq!(r, Err(-22));
}

/// Negative linesizes (vertically flipped sources) are normalized to a
/// tight positive-stride buffer, so scaling a flipped source must equal
/// scaling the vertically-flipped image with positive strides.
#[test]
fn negative_linesize_matches_flipped() {
    let fmt = 0; // yuv420p
    let (w, h) = (64, 48);
    let img = av_image_alloc(w, h, fmt, 32).expect("yuv420p alloc");
    // Fill with a gradient so the flip is observable.
    let mut data = img.data.clone();
    for p in 0..4 {
        if data[p].is_empty() {
            continue;
        }
        let ls = img.linesize[p] as usize;
        for y in 0..data[p].len() / ls {
            for x in 0..ls {
                data[p][y * ls + x] = (x * 3 + y * 5 + p * 17) as u8;
            }
        }
    }
    let pos: [&[u8]; 4] = [&data[0], &data[1], &data[2], &data[3]];
    let normal = ff_scale_image(37, 23, fmt, pos, img.linesize, w, h, fmt, None)
        .expect("positive stride");

    // Flipped view: the C convention is data[p] pointing at row 0 with the
    // rows running backwards; the Rust port takes the whole plane buffer
    // and reads row y at (ph - 1 - y) * |linesize|.
    let mut neg_linesize = img.linesize;
    let mut flipped: [Vec<u8>; 4] = Default::default();
    for p in 0..4 {
        if data[p].is_empty() {
            continue;
        }
        let ls = img.linesize[p] as usize;
        let ph = data[p].len() / ls;
        neg_linesize[p] = -img.linesize[p];
        // Rebuild the buffer in "memory order" for the negative-stride
        // convention: row y of the logical image at (ph-1-y)*ls.
        flipped[p] = vec![0u8; data[p].len()];
        for y in 0..ph {
            let src = y * ls;
            let dst = (ph - 1 - y) * ls;
            flipped[p][dst..dst + ls].copy_from_slice(&data[p][src..src + ls]);
        }
    }
    let neg: [&[u8]; 4] = [&flipped[0], &flipped[1], &flipped[2], &flipped[3]];
    let got = ff_scale_image(37, 23, fmt, neg, neg_linesize, w, h, fmt, None)
        .expect("negative stride");
    assert_eq!(got.linesize, normal.linesize);
    for p in 0..4 {
        assert_eq!(got.data[p], normal.data[p], "plane {p} differs");
    }
}
