//! Wave-337 image batch 31: deep decoder bit-exactness verification.
//!
//! This batch closes the remaining oracle-coverage gaps identified by the
//! crate audit (every image codec/parser/encoder in FFmpeg 9.1 libavcodec is
//! already ported; see the crate report). It deepens coverage of the codecs
//! the audit called out as under-verified:
//!
//! * **XWD decoder** (`libavcodec/xwddec.c`, this crate): all 21 pixel
//!   formats the upstream encoder accepts, at even (64x48) and odd (37x23)
//!   sizes — 42 fixtures. The previous suite only decoded `rgb24` 64x48.
//!   The odd-width 24-bit case (`bpad == 32`, width % 4 != 0) exercises the
//!   scan-line padding skip: upstream copies `rsize` bytes (row + padding)
//!   into a standard-linesize frame, while this port builds a tight frame and
//!   must copy only the `row_bytes` visible bytes (a regression here used to
//!   panic on the last row).
//! * **TIFF decoder via the `Decoder` trait** (`libavcodec/tiff.c`, this
//!   crate): the TIFF oracle drives the `decode_tiff` helper directly, so
//!   the `TiffDecoder` struct (open/send_packet/receive_frame) is exercised
//!   here on representative fixtures (packed RGB24 LZW, PAL8, MONOBLACK,
//!   RGBA, YUV420P, odd RGB24, GRAY16LE, planar GBRP).
//! * **QOI decoder** (`libavcodec/qoidec.c`, lives in `rustmpeg-codecs-video`,
//!   which this crate already depends on for the WebP VP8 path): rgb24/rgba,
//!   even/odd/1x1, solid (run opcode), smptebars and gradients (diff/luma/
//!   index opcodes).
//! * **JPEG-LS decoder** (`libavcodec/jpeglsdec.c`, `rustmpeg-codecs-video`):
//!   the 8-bit paths (gray/rgb24/bgr24) at even/odd/1x1 and predictors 0/1/2.
//!   The codecs-video decoder is 8-bit only; `gray16le` is rejected there
//!   (documented limitation, not exercised here).
//! * **Radiance HDR decoder** (`libavcodec/hdrdec.c`, `rustmpeg-codecs-video`):
//!   the old-style RLE path (width < 8: 1x1/4x4/7x3). The codecs-video
//!   decoder's new-style RLE path (width >= 8) returns zeroed planes and is
//!   out of scope for this crate (documented limitation).
//!
//! Every fixture under `tests/image31/` was produced by the system FFmpeg
//! 9.1 (Gyan full build): the image is encoded with the native encoder, then
//! decoded with the native decoder to tight `rawvideo` in the decoder's
//! native pixel format (PAL8 raw includes the 1024-byte palette after the
//! index plane; MONOWHITE raw is tight `ceil(w/8)` bytes per row). The
//! assertions are byte-exact — any mismatch is a decoder bug. No ffmpeg is
//! invoked at test time.
//!
//! Regeneration (system FFmpeg 9.1; `S` is the size):
//! * XWD: `ffmpeg -f lavfi -i testsrc2=size=S:rate=1:duration=1 -frames:v 1
//!   -c:v xwd -pix_fmt FMT out.xwd` then
//!   `ffmpeg -i out.xwd -f rawvideo -pix_fmt NATIVE out.raw` where NATIVE is
//!   the decoder output (rgb8/bgr8/rgb4_byte/bgr4_byte decode as pal8).
//! * QOI/HDR/JPEG-LS: same pattern with `-c:v qoi|hdr|jpegls`. Odd sizes use
//!   `testsrc2=size=64x48:rate=1:duration=1,scale=37:23` (testsrc2 itself
//!   rounds odd dimensions to even). JPEG-LS predictors use `-pred 0|2`.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_JPEGLS, AV_CODEC_ID_QOI, AV_CODEC_ID_RADIANCE_HDR, AV_CODEC_ID_TIFF, AV_CODEC_ID_XWD,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_image::tiff::TiffDecoder;
use rustmpeg_codecs_image::xwd::XwdDecoder;
use rustmpeg_codecs_video::hdr::HdrDecoder;
use rustmpeg_codecs_video::jpegls::JpegLsDecoder;
use rustmpeg_codecs_video::qoi::QoiDecoder;
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket};

// BE variants not exported by rustmpeg-util.
const AV_PIX_FMT_RGB565BE: i32 = 36;
const AV_PIX_FMT_RGB555BE: i32 = 38;
const AV_PIX_FMT_BGR565BE: i32 = 40;
const AV_PIX_FMT_BGR555BE: i32 = 42;
const AV_PIX_FMT_GBRPF32: i32 = 175;

fn open_dec<D: Decoder>(dec: &mut D, id: i32) {
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, id))
        .unwrap();
}

fn decode<D: Decoder>(dec: &mut D, id: i32, data: &[u8]) -> AVFrame {
    open_dec(dec, id);
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    dec.receive_frame().unwrap()
}

fn bpp_of(fmt: i32) -> usize {
    match fmt {
        AV_PIX_FMT_MONOWHITE | AV_PIX_FMT_GRAY8 => 1,
        AV_PIX_FMT_RGB565LE
        | AV_PIX_FMT_RGB565BE
        | AV_PIX_FMT_BGR565LE
        | AV_PIX_FMT_BGR565BE
        | AV_PIX_FMT_RGB555LE
        | AV_PIX_FMT_RGB555BE
        | AV_PIX_FMT_BGR555LE
        | AV_PIX_FMT_BGR555BE => 2,
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => 3,
        _ => 4,
    }
}

/// Compare a tight single-plane frame against the oracle rawvideo bytes,
/// row by row (the frame linesize may exceed the visible row width).
fn check_rows(f: &AVFrame, raw: &[u8], w: i32, h: i32, fmt: i32, name: &str) {
    assert_eq!(f.format, fmt, "{name}: pix_fmt {} != {fmt}", f.format);
    assert_eq!((f.width, f.height), (w, h), "{name}: dims");
    let rb = w as usize * bpp_of(fmt);
    let stride = f.linesize[0] as usize;
    let plane = f.plane(0);
    assert_eq!(raw.len(), rb * h as usize, "{name}: raw len");
    assert!(stride >= rb, "{name}: linesize {stride} < {rb}");
    for y in 0..h as usize {
        assert_eq!(
            &plane[y * stride..y * stride + rb],
            &raw[y * rb..(y + 1) * rb],
            "{name}: row {y}"
        );
    }
}

/// Compare a frame against the oracle rawvideo bytes using the plane layout
/// of `fmt` (tight planes; PAL8 raw is indices followed by the 256-entry
/// palette). Mirrors the TIFF oracle's plane walk.
fn check_tiff_frame(f: &AVFrame, raw: &[u8], w: i32, h: i32, fmt: i32, name: &str) {
    assert_eq!(f.format, fmt, "{name}: pix_fmt {} != {fmt}", f.format);
    assert_eq!((f.width, f.height), (w, h), "{name}: dims");
    let linesizes = av_image_fill_linesizes(fmt, w).expect("linesizes");
    let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).expect("plane sizes");
    if fmt == AV_PIX_FMT_PAL8 {
        let n = sizes[0] as usize;
        assert_eq!(&f.plane(0)[..n], &raw[..n], "{name}: indices");
        assert_eq!(
            &f.plane(1)[..1024],
            &raw[n..n + 1024],
            "{name}: palette"
        );
        assert_eq!(n + 1024, raw.len(), "{name}: raw len");
        return;
    }
    let mut pos = 0usize;
    for p in 0..4 {
        let n = sizes[p] as usize;
        if n == 0 {
            continue;
        }
        let plane = f.plane(p);
        assert!(plane.len() >= n, "{name}: plane {p} too short");
        assert_eq!(&plane[..n], &raw[pos..pos + n], "{name}: plane {p}");
        pos += n;
    }
    assert_eq!(pos, raw.len(), "{name}: raw len");
}

// ---------------------------------------------------------------------------
// XWD decoder (this crate) — all 21 encoder formats x {64x48, 37x23}
// ---------------------------------------------------------------------------

fn check_xwd(name: &str, data: &[u8], raw: &[u8], w: i32, h: i32, fmt: i32) {
    let mut dec = XwdDecoder::new();
    let f = decode(&mut dec, AV_CODEC_ID_XWD, data);
    assert_eq!(f.format, fmt, "{name}: pix_fmt");
    assert_eq!((f.width, f.height), (w, h), "{name}: dims");
    if fmt == AV_PIX_FMT_PAL8 {
        let n = w as usize * h as usize;
        assert_eq!(raw.len(), n + 1024, "{name}: raw len");
        assert_eq!(&f.plane(0)[..n], &raw[..n], "{name}: index plane");
        assert_eq!(
            &f.plane(1)[..1024],
            &raw[n..n + 1024],
            "{name}: palette"
        );
    } else if fmt == AV_PIX_FMT_MONOWHITE {
        // Tight frame has linesize == width (bpp_bytes 1) but only
        // ceil(w/8) visible bytes per row; the oracle raw is tight.
        let rb = (w as usize + 7) / 8;
        let stride = f.linesize[0] as usize;
        let plane = f.plane(0);
        assert_eq!(raw.len(), rb * h as usize, "{name}: raw len");
        for y in 0..h as usize {
            assert_eq!(
                &plane[y * stride..y * stride + rb],
                &raw[y * rb..(y + 1) * rb],
                "{name}: row {y}"
            );
        }
    } else {
        check_rows(&f, raw, w, h, fmt, name);
    }
}

macro_rules! xwd_case {
    ($name:literal, $w:expr, $h:expr, $fmt:expr) => {{
        let data = include_bytes!(concat!("image31/xwd/", $name, ".xwd"));
        let raw = include_bytes!(concat!("image31/xwd/", $name, ".raw"));
        check_xwd($name, data, raw, $w, $h, $fmt);
    }};
}

#[test]
fn xwd_even_64x48_all_formats() {
    xwd_case!("xwd_bgra_64x48", 64, 48, AV_PIX_FMT_BGRA);
    xwd_case!("xwd_rgba_64x48", 64, 48, AV_PIX_FMT_RGBA);
    xwd_case!("xwd_argb_64x48", 64, 48, AV_PIX_FMT_ARGB);
    xwd_case!("xwd_abgr_64x48", 64, 48, AV_PIX_FMT_ABGR);
    xwd_case!("xwd_rgb24_64x48", 64, 48, AV_PIX_FMT_RGB24);
    xwd_case!("xwd_bgr24_64x48", 64, 48, AV_PIX_FMT_BGR24);
    xwd_case!("xwd_rgb565be_64x48", 64, 48, AV_PIX_FMT_RGB565BE);
    xwd_case!("xwd_rgb565le_64x48", 64, 48, AV_PIX_FMT_RGB565LE);
    xwd_case!("xwd_bgr565be_64x48", 64, 48, AV_PIX_FMT_BGR565BE);
    xwd_case!("xwd_bgr565le_64x48", 64, 48, AV_PIX_FMT_BGR565LE);
    xwd_case!("xwd_rgb555be_64x48", 64, 48, AV_PIX_FMT_RGB555BE);
    xwd_case!("xwd_rgb555le_64x48", 64, 48, AV_PIX_FMT_RGB555LE);
    xwd_case!("xwd_bgr555be_64x48", 64, 48, AV_PIX_FMT_BGR555BE);
    xwd_case!("xwd_bgr555le_64x48", 64, 48, AV_PIX_FMT_BGR555LE);
    xwd_case!("xwd_rgb8_64x48", 64, 48, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_bgr8_64x48", 64, 48, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_rgb4_byte_64x48", 64, 48, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_bgr4_byte_64x48", 64, 48, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_pal8_64x48", 64, 48, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_gray_64x48", 64, 48, AV_PIX_FMT_GRAY8);
    xwd_case!("xwd_monow_64x48", 64, 48, AV_PIX_FMT_MONOWHITE);
}

#[test]
fn xwd_odd_37x23_all_formats() {
    xwd_case!("xwd_bgra_37x23", 37, 23, AV_PIX_FMT_BGRA);
    xwd_case!("xwd_rgba_37x23", 37, 23, AV_PIX_FMT_RGBA);
    xwd_case!("xwd_argb_37x23", 37, 23, AV_PIX_FMT_ARGB);
    xwd_case!("xwd_abgr_37x23", 37, 23, AV_PIX_FMT_ABGR);
    xwd_case!("xwd_rgb24_37x23", 37, 23, AV_PIX_FMT_RGB24);
    xwd_case!("xwd_bgr24_37x23", 37, 23, AV_PIX_FMT_BGR24);
    xwd_case!("xwd_rgb565be_37x23", 37, 23, AV_PIX_FMT_RGB565BE);
    xwd_case!("xwd_rgb565le_37x23", 37, 23, AV_PIX_FMT_RGB565LE);
    xwd_case!("xwd_bgr565be_37x23", 37, 23, AV_PIX_FMT_BGR565BE);
    xwd_case!("xwd_bgr565le_37x23", 37, 23, AV_PIX_FMT_BGR565LE);
    xwd_case!("xwd_rgb555be_37x23", 37, 23, AV_PIX_FMT_RGB555BE);
    xwd_case!("xwd_rgb555le_37x23", 37, 23, AV_PIX_FMT_RGB555LE);
    xwd_case!("xwd_bgr555be_37x23", 37, 23, AV_PIX_FMT_BGR555BE);
    xwd_case!("xwd_bgr555le_37x23", 37, 23, AV_PIX_FMT_BGR555LE);
    xwd_case!("xwd_rgb8_37x23", 37, 23, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_bgr8_37x23", 37, 23, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_rgb4_byte_37x23", 37, 23, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_bgr4_byte_37x23", 37, 23, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_pal8_37x23", 37, 23, AV_PIX_FMT_PAL8);
    xwd_case!("xwd_gray_37x23", 37, 23, AV_PIX_FMT_GRAY8);
    xwd_case!("xwd_monow_37x23", 37, 23, AV_PIX_FMT_MONOWHITE);
}

/// Truncated prefixes, single-byte mutations and random buffers must never
/// panic, whatever the XWD decoder returns.
#[test]
fn xwd_never_panics() {
    let samples: [&[u8]; 4] = [
        include_bytes!("image31/xwd/xwd_rgb24_37x23.xwd"),
        include_bytes!("image31/xwd/xwd_monow_37x23.xwd"),
        include_bytes!("image31/xwd/xwd_pal8_37x23.xwd"),
        include_bytes!("image31/xwd/xwd_argb_64x48.xwd"),
    ];
    let mut st: u32 = 0x1234_5678;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    for s in samples {
        for cut in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 64, 100, s.len() / 2, s.len() - 1] {
            if cut <= s.len() {
                let mut dec = XwdDecoder::new();
                open_dec(&mut dec, AV_CODEC_ID_XWD);
                let _ = dec.send_packet(Some(&AVPacket::new(&s[..cut])));
                let _ = dec.receive_frame();
            }
        }
        for _ in 0..8 {
            let mut m = s.to_vec();
            let at = (rnd() as usize) % m.len();
            m[at] ^= (rnd() as u8) | 1;
            let mut dec = XwdDecoder::new();
            open_dec(&mut dec, AV_CODEC_ID_XWD);
            let _ = dec.send_packet(Some(&AVPacket::new(&m)));
            let _ = dec.receive_frame();
        }
    }
    for _ in 0..32 {
        let len = (rnd() as usize) % 4096;
        let mut buf = vec![0u8; len];
        for b in buf.iter_mut() {
            *b = rnd() as u8;
        }
        let mut dec = XwdDecoder::new();
        open_dec(&mut dec, AV_CODEC_ID_XWD);
        let _ = dec.send_packet(Some(&AVPacket::new(&buf)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------------------
// QOI decoder (rustmpeg-codecs-video)
// ---------------------------------------------------------------------------

macro_rules! qoi_case {
    ($name:literal, $w:expr, $h:expr, $fmt:expr) => {{
        let data = include_bytes!(concat!("image31/qoi/", $name, ".qoi"));
        let raw = include_bytes!(concat!("image31/qoi/", $name, ".raw"));
        let mut dec = QoiDecoder::new();
        let f = decode(&mut dec, AV_CODEC_ID_QOI, data);
        check_rows(&f, raw, $w, $h, $fmt, $name);
    }};
}

#[test]
fn qoi_decoder_all_opcodes() {
    qoi_case!("qoi_rgb24_64x48", 64, 48, AV_PIX_FMT_RGB24);
    qoi_case!("qoi_rgba_64x48", 64, 48, AV_PIX_FMT_RGBA);
    qoi_case!("qoi_rgb24_37x23", 37, 23, AV_PIX_FMT_RGB24);
    qoi_case!("qoi_rgba_37x23", 37, 23, AV_PIX_FMT_RGBA);
    qoi_case!("qoi_rgb24_1x1", 1, 1, AV_PIX_FMT_RGB24);
    qoi_case!("qoi_rgba_1x1", 1, 1, AV_PIX_FMT_RGBA);
    // solid: QOI_OP_RUN-heavy; smptebars/gradients: index/diff/luma/RGB/RGBA.
    qoi_case!("qoi_rgb24_solid", 64, 48, AV_PIX_FMT_RGB24);
    qoi_case!("qoi_rgba_solid", 64, 48, AV_PIX_FMT_RGBA);
    qoi_case!("qoi_rgb24_smpte", 64, 48, AV_PIX_FMT_RGB24);
    qoi_case!("qoi_rgba_grad", 64, 48, AV_PIX_FMT_RGBA);
}

#[test]
fn qoi_never_panics() {
    let s: &[u8] = include_bytes!("image31/qoi/qoi_rgba_64x48.qoi");
    for cut in [0usize, 1, 2, 4, 8, 13, 14, 15, 20, 64, s.len() / 2, s.len() - 1] {
        if cut <= s.len() {
            let mut dec = QoiDecoder::new();
            open_dec(&mut dec, AV_CODEC_ID_QOI);
            let _ = dec.send_packet(Some(&AVPacket::new(&s[..cut])));
            let _ = dec.receive_frame();
        }
    }
    let mut st: u32 = 0x9e37_79b9;
    for _ in 0..64 {
        let mut m = s.to_vec();
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        let at = (st as usize) % m.len();
        m[at] ^= (st as u8) | 1;
        let mut dec = QoiDecoder::new();
        open_dec(&mut dec, AV_CODEC_ID_QOI);
        let _ = dec.send_packet(Some(&AVPacket::new(&m)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------------------
// JPEG-LS decoder (rustmpeg-codecs-video, 8-bit paths)
// ---------------------------------------------------------------------------

macro_rules! jls_case {
    ($name:literal, $w:expr, $h:expr, $fmt:expr) => {{
        let data = include_bytes!(concat!("image31/jpegls/", $name, ".jls"));
        let raw = include_bytes!(concat!("image31/jpegls/", $name, ".raw"));
        let mut dec = JpegLsDecoder::new();
        let f = decode(&mut dec, AV_CODEC_ID_JPEGLS, data);
        check_rows(&f, raw, $w, $h, $fmt, $name);
    }};
}

#[test]
fn jpegls_decoder_8bit() {
    jls_case!("jls_gray_64x48", 64, 48, AV_PIX_FMT_GRAY8);
    jls_case!("jls_rgb24_64x48", 64, 48, AV_PIX_FMT_RGB24);
    jls_case!("jls_bgr24_64x48", 64, 48, AV_PIX_FMT_RGB24);
    jls_case!("jls_gray_37x23", 37, 23, AV_PIX_FMT_GRAY8);
    jls_case!("jls_rgb24_37x23", 37, 23, AV_PIX_FMT_RGB24);
    jls_case!("jls_bgr24_37x23", 37, 23, AV_PIX_FMT_RGB24);
    jls_case!("jls_gray_1x1", 1, 1, AV_PIX_FMT_GRAY8);
    jls_case!("jls_rgb24_1x1", 1, 1, AV_PIX_FMT_RGB24);
    // Predictor variants (default left=1 covered above; 0=none, 2=median).
    jls_case!("jls_gray_pred0", 64, 48, AV_PIX_FMT_GRAY8);
    jls_case!("jls_gray_pred2", 64, 48, AV_PIX_FMT_GRAY8);
    jls_case!("jls_rgb24_pred0", 64, 48, AV_PIX_FMT_RGB24);
    jls_case!("jls_rgb24_pred2", 64, 48, AV_PIX_FMT_RGB24);
}

#[test]
fn jpegls_never_panics() {
    let s: &[u8] = include_bytes!("image31/jpegls/jls_rgb24_37x23.jls");
    for cut in [0usize, 1, 2, 3, 4, 8, 16, 32, 64, s.len() / 2, s.len() - 1] {
        if cut <= s.len() {
            let mut dec = JpegLsDecoder::new();
            open_dec(&mut dec, AV_CODEC_ID_JPEGLS);
            let _ = dec.send_packet(Some(&AVPacket::new(&s[..cut])));
            let _ = dec.receive_frame();
        }
    }
    let mut st: u32 = 0xc2b2_ae35;
    for _ in 0..64 {
        let mut m = s.to_vec();
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        let at = (st as usize) % m.len();
        m[at] ^= (st as u8) | 1;
        let mut dec = JpegLsDecoder::new();
        open_dec(&mut dec, AV_CODEC_ID_JPEGLS);
        let _ = dec.send_packet(Some(&AVPacket::new(&m)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------------------
// Radiance HDR decoder (rustmpeg-codecs-video, old-style RLE path)
// ---------------------------------------------------------------------------
//
// Only width < 8 is exercised: the codecs-video HdrDecoder's new-style RLE
// path (width >= 8) returns zeroed planes (a bug in that crate, out of scope
// here). The old-style path below is the same code that handles 1x1.

macro_rules! hdr_case {
    ($name:literal, $w:expr, $h:expr) => {{
        let name = $name;
        let data = include_bytes!(concat!("image31/hdr/", $name, ".hdr"));
        let raw = include_bytes!(concat!("image31/hdr/", $name, ".raw"));
        let mut dec = HdrDecoder::new();
        let f = decode(&mut dec, AV_CODEC_ID_RADIANCE_HDR, data);
        assert_eq!(f.format, AV_PIX_FMT_GBRPF32, "{name}: pix_fmt");
        assert_eq!((f.width, f.height), ($w, $h), "{name}: dims");
        let w = $w as usize;
        let h = $h as usize;
        let plane = w * h * 4;
        assert_eq!(raw.len(), plane * 3, "{name}: raw len");
        for p in 0..3 {
            let stride = f.linesize[p] as usize;
            let got = f.plane(p);
            assert!(stride >= w * 4, "{name}: plane {p} linesize");
            for y in 0..h {
                assert_eq!(
                    &got[y * stride..y * stride + w * 4],
                    &raw[p * plane + y * w * 4..p * plane + (y + 1) * w * 4],
                    "{name}: plane {p} row {y}"
                );
            }
        }
    }};
}

#[test]
fn hdr_decoder_old_style_rle() {
    hdr_case!("hdr_gbrpf32_1x1", 1, 1);
    hdr_case!("hdr_gbrpf32_4x4", 4, 4);
    hdr_case!("hdr_gbrpf32_7x3", 7, 3);
}

#[test]
fn hdr_never_panics() {
    let s: &[u8] = include_bytes!("image31/hdr/hdr_gbrpf32_4x4.hdr");
    for cut in [0usize, 1, 2, 4, 8, 16, 32, 64, s.len() / 2, s.len() - 1] {
        if cut <= s.len() {
            let mut dec = HdrDecoder::new();
            open_dec(&mut dec, AV_CODEC_ID_RADIANCE_HDR);
            let _ = dec.send_packet(Some(&AVPacket::new(&s[..cut])));
            let _ = dec.receive_frame();
        }
    }
    let mut st: u32 = 0x27d4_eb2f;
    for _ in 0..64 {
        let mut m = s.to_vec();
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        let at = (st as usize) % m.len();
        m[at] ^= (st as u8) | 1;
        let mut dec = HdrDecoder::new();
        open_dec(&mut dec, AV_CODEC_ID_RADIANCE_HDR);
        let _ = dec.send_packet(Some(&AVPacket::new(&m)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------------------
// TIFF decoder via the Decoder trait (this crate)
// ---------------------------------------------------------------------------
//
// The TIFF oracle (oracle_tiff.rs) drives the `decode_tiff` helper directly;
// the `TiffDecoder` struct (open/send_packet/receive_frame) had no coverage.
// It is a thin wrapper over the same state machine, so the same oracle
// fixtures/references apply. Representative formats: packed RGB24 (LZW),
// PAL8, MONOBLACK, RGBA, YUV420P, odd RGB24, GRAY16LE and planar GBRP.

macro_rules! tiff_case {
    ($name:literal, $base:literal, $w:expr, $h:expr, $fmt:expr) => {{
        let tif = include_bytes!(concat!($base, ".tif"));
        let raw = include_bytes!(concat!($base, ".raw"));
        let mut dec = TiffDecoder::new();
        dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_TIFF))
            .unwrap();
        dec.send_packet(Some(&AVPacket::new(tif))).unwrap();
        let f = dec.receive_frame().unwrap();
        check_tiff_frame(&f, raw, $w, $h, $fmt, $name);
    }};
}

#[test]
fn tiff_decoder_trait() {
    tiff_case!("rgb24_lzw", "fixtures/tiff/rgb24_lzw", 48, 32, AV_PIX_FMT_RGB24);
    tiff_case!("pal8_packbits", "fixtures/tiff/pal8_packbits", 48, 32, AV_PIX_FMT_PAL8);
    tiff_case!("monob_packbits", "fixtures/tiff/monob_packbits", 48, 32, AV_PIX_FMT_MONOBLACK);
    tiff_case!("rgba_packbits", "fixtures/tiff/rgba_packbits", 48, 32, AV_PIX_FMT_RGBA);
    tiff_case!("yuv420p_packbits", "fixtures/tiff/yuv420p_packbits", 48, 32, AV_PIX_FMT_YUV420P);
    tiff_case!("rgb_odd_packbits", "fixtures/tiff/rgb_odd_packbits", 37, 23, AV_PIX_FMT_RGB24);
    tiff_case!("gray16_packbits", "fixtures/tiff/gray16_packbits", 48, 32, AV_PIX_FMT_GRAY16LE);
    tiff_case!("planar_rgb", "fixtures/tiff/planar_rgb", 8, 6, AV_PIX_FMT_GBRP);
}
