//! Byte-exact comparison of `rustmpeg-swscale` against the system FFmpeg 9.1
//! oracle.
//!
//! Fixtures live under `tests/convert/`: `manifest.txt` lists
//! `name src_fmt dst_fmt src_w src_h dst_w dst_h flags src_bytes ref_bytes`,
//! `NAME.src` is the raw input frame and `NAME.ref` the oracle's raw output.
//! Inputs and references were produced with `ffmpeg -cpuflags 0` (pure C
//! swscale).

use std::fs;
use std::path::{Path, PathBuf};

use rustmpeg_swscale::scale::SwsContext;
use rustmpeg_swscale::sws_scale_frame;
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::{AVBuffer, AVFrame};

fn convert_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/convert")
}

struct Fixture {
    name: String,
    src_fmt: i32,
    dst_fmt: i32,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    flags: i32,
    src_bytes: usize,
    ref_bytes: usize,
}

fn fmt_by_name(name: &str) -> i32 {
    use rustmpeg_swscale::fmt as sf;
    if let Some(f) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
        return f;
    }
    // Native-endian aliases accepted by the FFmpeg CLI but absent from the
    // descriptor name table.
    match name {
        "rgb32" => sf::AV_PIX_FMT_RGB32,
        "rgb32_1" => sf::AV_PIX_FMT_RGB32_1,
        "bgr32" => sf::AV_PIX_FMT_BGR32,
        "bgr32_1" => sf::AV_PIX_FMT_BGR32_1,
        _ => panic!("unknown pixel format {name}"),
    }
}

fn load_manifest() -> Vec<Fixture> {
    let text = fs::read_to_string(convert_dir().join("manifest.txt")).expect("manifest.txt");
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        assert!(f.len() >= 10, "bad manifest line: {line}");
        out.push(Fixture {
            name: f[0].to_string(),
            src_fmt: fmt_by_name(f[1]),
            dst_fmt: fmt_by_name(f[2]),
            src_w: f[3].parse().unwrap(),
            src_h: f[4].parse().unwrap(),
            dst_w: f[5].parse().unwrap(),
            dst_h: f[6].parse().unwrap(),
            flags: f[7].parse().unwrap(),
            src_bytes: f[8].parse().unwrap(),
            ref_bytes: f[9].parse().unwrap(),
        });
    }
    out
}

/// Build an `AVFrame` with tight linesizes from raw plane data.
fn frame_from_raw(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let linesizes = av_image_fill_linesizes(fmt, w).unwrap();
    let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).unwrap();
    let mut frame = AVFrame::new();
    frame.width = w;
    frame.height = h;
    frame.format = fmt;
    let mut off = 0usize;
    for p in 0..4 {
        frame.linesize[p] = linesizes[p];
        if sizes[p] > 0 {
            let n = sizes[p] as usize;
            frame.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + n]));
            frame.data_offset[p] = 0;
            off += n;
        }
    }
    assert_eq!(off, raw.len(), "raw frame size mismatch for fmt {fmt}");
    frame
}

/// Serialize an `AVFrame` to tight raw plane data (rawvideo layout).
fn frame_to_raw(frame: &AVFrame) -> Vec<u8> {
    let linesizes = av_image_fill_linesizes(frame.format, frame.width).unwrap();
    let sizes = av_image_fill_plane_sizes(frame.format, frame.height, &linesizes).unwrap();
    let mut out = Vec::new();
    for p in 0..4 {
        if sizes[p] > 0 {
            let plane = frame.plane(p);
            let stride = frame.linesize[p] as usize;
            let row = linesizes[p] as usize;
            let height = plane_height(frame, p);
            for y in 0..height {
                out.extend_from_slice(&plane[y * stride..y * stride + row]);
            }
        }
    }
    out
}

fn plane_height(frame: &AVFrame, p: usize) -> usize {
    let desc = rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get(frame.format).unwrap();
    let vsub = desc.log2_chroma_h as usize;
    if p == 1 || p == 2 {
        ((frame.height as usize) + (1 << vsub) - 1) >> vsub
    } else {
        frame.height as usize
    }
}

#[test]
fn oracle_matrix_byte_exact() {
    let fixtures = load_manifest();
    assert!(!fixtures.is_empty(), "no fixtures");
    let dir = convert_dir();
    let mut failures = Vec::new();
    for fx in &fixtures {
        let src_raw = fs::read(dir.join(format!("{}.src", fx.name))).expect("src fixture");
        let reference = fs::read(dir.join(format!("{}.ref", fx.name))).expect("ref fixture");
        assert_eq!(src_raw.len(), fx.src_bytes, "{}: src size", fx.name);
        assert_eq!(reference.len(), fx.ref_bytes, "{}: ref size", fx.name);

        let src = frame_from_raw(fx.src_fmt, fx.src_w, fx.src_h, &src_raw);
        let ctx = SwsContext {
            src_w: fx.src_w,
            src_h: fx.src_h,
            src_fmt: fx.src_fmt,
            dst_w: fx.dst_w,
            dst_h: fx.dst_h,
            dst_fmt: fx.dst_fmt,
            flags: fx.flags,
            param: [0.0, 0.6],
        };
        let out = match sws_scale_frame(&src, &ctx) {
            Ok(f) => f,
            Err(e) => {
                failures.push(format!("{}: converter error {}", fx.name, e.code()));
                continue;
            }
        };
        let got = frame_to_raw(&out);
        if got != reference {
            let first = got
                .iter()
                .zip(reference.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(reference.len()));
            let diff = got
                .iter()
                .zip(reference.iter())
                .filter(|(a, b)| a != b)
                .count();
            let ctx_lo = first.saturating_sub(4).min(got.len());
            let ctx_hi = (first + 4).min(got.len());
            failures.push(format!(
                "{}: {} differing bytes, first at {}: got {:?} want {:?} (len got {} want {})",
                fx.name,
                diff,
                first,
                &got[ctx_lo..ctx_hi],
                &reference[ctx_lo..ctx_hi.min(reference.len())],
                got.len(),
                reference.len()
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "{} of {} fixtures differ from the oracle:\n{}",
            failures.len(),
            fixtures.len(),
            failures.join("\n")
        );
    }
}

#[test]
fn unported_planar_rgb_formats_return_an_error() {
    // 32-bit integer planar RGB has no ported reader: the general graph must
    // reject it instead of panicking or reading planes that are not there.
    // (Half-float GBRP/GBRAP are ported and covered by the oracle matrix.)
    for name in ["gbrap32be", "gbrap32le"] {
        let src_fmt = fmt_by_name(name);
        let mut src = AVFrame::new();
        src.width = 4;
        src.height = 4;
        src.format = src_fmt;
        let ctx = SwsContext::new(4, 4, src_fmt, 4, 4, fmt_by_name("yuv420p"), 4);
        match sws_scale_frame(&src, &ctx) {
            Err(e) => assert_eq!(e.code(), -22, "{name}"),
            Ok(_) => panic!("{name}: expected an error"),
        }
    }
}

/// Build an `AVFrame` of zeroed planes with tight linesizes.
fn zero_frame(fmt: i32, w: i32, h: i32) -> AVFrame {
    let linesizes = av_image_fill_linesizes(fmt, w).unwrap();
    let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).unwrap();
    let mut frame = AVFrame::new();
    frame.width = w;
    frame.height = h;
    frame.format = fmt;
    for p in 0..4 {
        frame.linesize[p] = linesizes[p];
        if sizes[p] > 0 {
            frame.buf[p] = Some(AVBuffer::from_bytes(&vec![0u8; sizes[p] as usize]));
            frame.data_offset[p] = 0;
        }
    }
    frame
}

#[test]
fn msb_and_semi_planar_output_paths_are_ported() {
    // Every MSB planar YUV / 9-16-bit semi-planar destination must go through
    // the general graph instead of being rejected (output.c
    // yuv2msbplane*/yuv2p01x*/yuv2nv12cX_16). Scaling keeps the test on the
    // general graph rather than an unscaled wrapper.
    let src_fmt = fmt_by_name("yuv420p");
    let src = zero_frame(src_fmt, 16, 12);
    for name in [
        "yuv444p10msble",
        "yuv444p10msbbe",
        "yuv444p12msble",
        "yuv444p12msbbe",
        "p010le",
        "p010be",
        "p012le",
        "p012be",
        "nv20le",
        "nv20be",
        "p016le",
        "p016be",
        "p210le",
        "p410le",
        "p216le",
    ] {
        let dst_fmt = fmt_by_name(name);
        let ctx = SwsContext::new(16, 12, src_fmt, 20, 18, dst_fmt, 4);
        match sws_scale_frame(&src, &ctx) {
            Ok(_) => {}
            Err(e) => panic!("{name}: converter error {}", e.code()),
        }
    }
}

#[test]
fn packed_yuv_and_float_gray_output_paths_are_ported() {
    // The 16-bit packed YUV destinations (Y210/Y212/Y216, XV30/XV36/XV48,
    // AYUV64, YA16) and the float gray writers are selected by
    // ff_sws_init_output_funcs; none may be rejected.
    let src_fmt = fmt_by_name("yuv420p");
    let src = zero_frame(src_fmt, 16, 12);
    for name in [
        "ya16le",
        "ya16be",
        "y210le",
        "y212le",
        "y216le",
        "xv30le",
        "xv36le",
        "xv36be",
        "xv48le",
        "xv48be",
        "ayuv64le",
        "ayuv64be",
        "ayuv",
        "vuya",
        "vuyx",
        "uyva",
        "monow",
        "monob",
        "grayf32le",
        "grayf32be",
    ] {
        let dst_fmt = fmt_by_name(name);
        let ctx = SwsContext::new(16, 12, src_fmt, 20, 18, dst_fmt, 4);
        match sws_scale_frame(&src, &ctx) {
            Ok(_) => {}
            Err(e) => panic!("{name}: converter error {}", e.code()),
        }
    }
}

#[test]
fn half_float_planar_rgb_inputs_are_ported() {
    // GBRPF16/GBRAPF16 (LE and BE) go through the general graph's half-float
    // readers (`planar_rgbf16_to_y/_uv/_a`, `half2float` tables).
    for (name, alpha) in [
        ("gbrpf16le", false),
        ("gbrpf16be", false),
        ("gbrapf16le", true),
        ("gbrapf16be", true),
    ] {
        let src_fmt = fmt_by_name(name);
        let src = zero_frame(src_fmt, 16, 12);
        let dst_fmt = if alpha {
            fmt_by_name("yuva420p")
        } else {
            fmt_by_name("yuv420p")
        };
        let ctx = SwsContext::new(16, 12, src_fmt, 20, 18, dst_fmt, 4);
        match sws_scale_frame(&src, &ctx) {
            Ok(_) => {}
            Err(e) => panic!("{name}: converter error {}", e.code()),
        }
    }
}
