//! Batch 24 oracle tests.
//!
//! Fixtures live under `tests/<codec>/` and were produced with system
//! ffmpeg 9.1 (no ffmpeg binary is needed at test time):
//!
//! * `proresenc_kostya.c` + `proresenc_kostya_common.c` - the `prores_ks`
//!   encoder. `tests/proresenc_kostya/*.hex` hold the raw input frame and the
//!   exact packet bytes written by `ffmpeg -c:v prores_ks -f data`; the tests
//!   assert BYTE-IDENTICAL packets for six pixel-format/profile/option
//!   combinations.
//! * `sheervideo.c` - the SheerVideo decoder. `tests/sheervideo/*.pkt` are
//!   Bl16 packet payloads from the FATE-derived samples
//!   `8bw_4_2_2_{p,i}.mov` (samples.ffmpeg.org ticket 5628); each test asserts
//!   the PIXEL-EXACT MD5 of the decoded `yuv422p` frame against ffmpeg 9.1.
//! * `sanm.c` - the SANM/Smush decoder. `tests/sanm/` holds the 16 video
//!   packets of the FATE sample `smush/ronin_part.znm` (last one truncated
//!   like the partial file) plus the MD5 of every frame ffmpeg 9.1 outputs;
//!   the BL16 path must match every frame exactly and report
//!   `AVERROR_INVALIDDATA` on the truncated packet, exactly like ffmpeg.
//!
//! All codecs are also fed truncated/garbage input to prove they never panic.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PRORES, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::proresenc_kostya::{
    ProresKostyaEncoder, ProresKostyaOptions,
};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, av_pix_fmt_from_name, AVBuffer, AVFrame, AVPacket, AVERROR_EOF};

/// `AV_PIX_FMT_YUVA444P10LE` (not declared by `rustmpeg-util`).
const AV_PIX_FMT_YUVA444P10LE: i32 = 91;

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

struct Case {
    name: String,
    w: usize,
    h: usize,
    pix: i32,
    opts: ProresKostyaOptions,
    input: Vec<u8>,
    pkt: Vec<u8>,
}

fn load(name: &str) -> Case {
    let path = format!(
        "{}/tests/proresenc_kostya/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        w: 0,
        h: 0,
        pix: -1,
        opts: ProresKostyaOptions::default(),
        input: Vec::new(),
        pkt: Vec::new(),
    };
    for line in txt.lines() {
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "pix" => c.pix = av_pix_fmt_from_name(v).unwrap(),
            "profile" => {
                c.opts.profile = match v {
                    "auto" => -1,
                    "proxy" => 0,
                    "lt" => 1,
                    "standard" => 2,
                    "hq" => 3,
                    "4444" => 4,
                    "4444xq" => 5,
                    other => panic!("{name}: unknown profile {other}"),
                }
            }
            "mbs" => c.opts.mbs_per_slice = v.parse().unwrap(),
            "bits_per_mb" => c.opts.bits_per_mb = v.parse().unwrap(),
            "alpha_bits" => c.opts.alpha_bits = v.parse().unwrap(),
            "in" => c.input = unhex(v),
            "pkt" => c.pkt = unhex(v),
            _ => {}
        }
    }
    assert!(!c.input.is_empty(), "{name}: no input");
    assert!(!c.pkt.is_empty(), "{name}: no packet");
    c
}

/// Build an `AVFrame` from tight-packed raw bytes (the rawvideo layout).
fn frame_from_raw(pix: i32, w: usize, h: usize, raw: &[u8]) -> AVFrame {
    let desc = av_pix_fmt_desc_get(pix).unwrap();
    let mut f = AVFrame::new();
    f.format = pix;
    f.width = w as i32;
    f.height = h as i32;
    let mut off = 0usize;
    let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
    assert!(desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0, "planar only");
    for p in 0..8usize {
        if !desc
            .comp
            .iter()
            .take(desc.nb_components as usize)
            .any(|c| c.plane as usize == p)
        {
            continue;
        }
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        let stride = (w >> shift_w) * bytes;
        let n = stride * (h >> shift_h);
        f.linesize[p] = stride as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + n]));
        off += n;
    }
    assert_eq!(off, raw.len(), "raw input size mismatch");
    f
}

fn check(c: &Case) {
    let mut enc = ProresKostyaEncoder::with_options(c.opts.clone());
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PRORES);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = c.pix;
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));

    let mut frame = frame_from_raw(c.pix, c.w, c.h, &c.input);
    frame.pts = 0;
    frame.pkt_duration = 1;
    frame.time_base = rustmpeg_util::AVRational::new(1, 25);
    enc.send_frame(Some(&frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(
        pkt.data().len(),
        c.pkt.len(),
        "{}: packet size (ours {}, ref {})",
        c.name,
        pkt.data().len(),
        c.pkt.len()
    );
    let mut first_diff = None;
    for (i, (a, b)) in pkt.data().iter().zip(c.pkt.iter()).enumerate() {
        if a != b {
            first_diff = Some((i, *a, *b));
            break;
        }
    }
    assert_eq!(
        first_diff, None,
        "{}: packet bytes differ (ours {} bytes, ref {} bytes)",
        c.name,
        pkt.data().len(),
        c.pkt.len()
    );
    assert_eq!(pkt.data(), &c.pkt[..], "{}: packet payload", c.name);
    assert_eq!(pkt.flags, rustmpeg_util::pkt_flag::KEY, "{}: flags", c.name);
    assert_eq!(pkt.pts, 0, "{}: pts", c.name);
    assert_eq!(pkt.dts, 0, "{}: dts", c.name);
    assert_eq!(pkt.duration, 1, "{}: duration", c.name);
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn prores_ks_yuv422p10_64x32() {
    check(&load("c422_64x32"));
}

#[test]
fn prores_ks_yuv444p10_48x32() {
    check(&load("c444_48x32"));
}

#[test]
fn prores_ks_yuva444p10_40x24() {
    check(&load("ca444_40x24"));
}

#[test]
fn prores_ks_yuva444p10_alpha8_40x24() {
    check(&load("ca444_8b_40x24"));
}

#[test]
fn prores_ks_yuv422p10_mbs2_64x32() {
    check(&load("c422_mbs2_64x32"));
}

#[test]
fn prores_ks_yuv422p10_odd_50x26() {
    check(&load("c422_odd_50x26"));
}

/// Deterministic pseudo-random bytes.
fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

/// Frames smaller than the declared geometry, random planes and empty frames
/// never panic (the port reads out of bounds as 0 instead of faulting).
#[test]
fn prores_ks_truncated_frames_never_panic() {
    for seed in 0..6u64 {
        let mut enc = ProresKostyaEncoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PRORES);
        par.width = 32;
        par.height = 16;
        par.format = AV_PIX_FMT_YUV422P10LE;
        enc.open(&par).unwrap();
        let raw = lcg_bytes(seed + 1, 12);
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV422P10LE;
        f.width = 32;
        f.height = 16;
        f.linesize[0] = 4;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw));
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }
    // Random packets through a fresh encoder with random sizes.
    for seed in 0..8u64 {
        let raw = lcg_bytes(seed, 64 + seed as usize * 7);
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUVA444P10LE;
        f.width = 40;
        f.height = 24;
        f.linesize[0] = 3;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw));
        let mut enc = ProresKostyaEncoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PRORES);
        par.width = 40;
        par.height = 24;
        par.format = AV_PIX_FMT_YUVA444P10LE;
        enc.open(&par).unwrap();
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }
}

// ---------------------------------------------------------------------------
// SheerVideo (libavcodec/sheervideo.c) - sample from FATE via
// https://samples.ffmpeg.org/ffmpeg-bugs/trac/ticket5628/
// ---------------------------------------------------------------------------

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_image::sheervideo::SheerVideoDecoder;
use rustmpeg_util::AvMd5;

fn md5_hex(data: &[u8]) -> String {
    AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Flatten a decoded frame to the tight-packed rawvideo layout the ffmpeg
/// oracle writes (`-f rawvideo`).
fn frame_to_raw(frame: &AVFrame) -> Vec<u8> {
    let desc = av_pix_fmt_desc_get(frame.format).unwrap();
    let mut out = Vec::new();
    let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
    for p in 0..8usize {
        if !desc
            .comp
            .iter()
            .take(desc.nb_components as usize)
            .any(|c| c.plane as usize == p)
        {
            continue;
        }
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        let row = (frame.width as usize >> shift_w) * bytes;
        let rows = frame.height as usize >> shift_h;
        let stride = frame.linesize[p] as usize;
        let plane = frame.plane(p);
        for y in 0..rows {
            let off = y * stride;
            out.extend_from_slice(&plane[off.min(plane.len())..(off + row).min(plane.len())]);
            if off + row > plane.len() {
                out.resize(out.len() + (off + row).saturating_sub(plane.len()), 0);
            }
        }
    }
    out
}

struct SheerCase {
    pkt: &'static str,
    md5: &'static str,
}

fn check_sheer(c: &SheerCase) {
    let path = format!(
        "{}/tests/sheervideo/{}",
        env!("CARGO_MANIFEST_DIR"),
        c.pkt
    );
    let pkt = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut dec = SheerVideoDecoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SHEERVIDEO);
    par.width = 1920;
    par.height = 1080;
    dec.open(&par).unwrap();
    let mut p = AVPacket::new(&pkt);
    p.pts = 0;
    dec.send_packet(Some(&p)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.width, 1920);
    assert_eq!(frame.height, 1080);
    let raw = frame_to_raw(&frame);
    assert_eq!(raw.len(), 1920 * 1080 * 2, "{}: raw size", c.pkt);
    assert_eq!(md5_hex(&raw), c.md5, "{}: pixel-exact MD5", c.pkt);
}

#[test]
fn sheer_ybyr_progressive_packet0() {
    check_sheer(&SheerCase {
        pkt: "p_00.pkt",
        md5: "47eeda6dada463d39ec6fdb09ccd82be",
    });
}

#[test]
fn sheer_ybyr_progressive_packet1() {
    check_sheer(&SheerCase {
        pkt: "p_01.pkt",
        md5: "c5105c8504014cec18324ce1a79758be",
    });
}

#[test]
fn sheer_ybyr_interlaced_packet0() {
    check_sheer(&SheerCase {
        pkt: "i_00.pkt",
        md5: "b6f00c8dcdf1983d4ff87c9cd0ab192d",
    });
}

/// Arbitrary prefixes and random bytes never panic.
#[test]
fn sheer_truncation_never_panics() {
    let path = format!(
        "{}/tests/sheervideo/p_00.pkt",
        env!("CARGO_MANIFEST_DIR")
    );
    let pkt = std::fs::read(&path).unwrap();
    let mut dec = SheerVideoDecoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SHEERVIDEO);
    par.width = 1920;
    par.height = 1080;
    dec.open(&par).unwrap();
    for cut in [0usize, 1, 4, 19, 20, 21, 64, 128, 1024, 65536, pkt.len() / 2, pkt.len() - 1] {
        let mut p = AVPacket::new(&pkt[..cut]);
        let _ = dec.send_packet(Some(&p));
        let _ = dec.receive_frame();
    }
    for seed in 0..16u64 {
        let raw = lcg_bytes(seed, (seed as usize * 13) % 4000);
        let mut p = AVPacket::new(&raw);
        let _ = dec.send_packet(Some(&p));
        let _ = dec.receive_frame();
    }
}


// ---------------------------------------------------------------------------
// SANM (libavcodec/sanm.c) - FATE sample smush/ronin_part.znm
// ---------------------------------------------------------------------------

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SANM;
use rustmpeg_codecs_image::sanm::SanmDecoder;

/// Packet sizes of `tests/sanm/packets.bin` (the Bl16 chunks of the sample,
/// last one truncated like the partial FATE file) and the MD5 of every frame
/// ffmpeg 9.1 outputs for them (rgb565le 640x480).
#[test]
fn sanm_bl16_matches_ffmpeg() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/sanm/");
    let all = std::fs::read(format!("{base}packets.bin")).unwrap();
    let sizes: Vec<usize> = std::fs::read_to_string(format!("{base}packet_sizes.txt"))
        .unwrap()
        .lines()
        .map(|l| l.trim().parse().unwrap())
        .collect();
    let expected: Vec<String> = std::fs::read_to_string(format!("{base}frame_md5.txt"))
        .unwrap()
        .lines()
        .map(|l| l.trim().to_string())
        .collect();

    let mut dec = SanmDecoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SANM);
    par.width = 640;
    par.height = 480;
    dec.open(&par).unwrap();

    let mut off = 0usize;
    let mut frames = Vec::new();
    let mut last_err = None;
    for (i, size) in sizes.iter().enumerate() {
        let p = AVPacket::new(&all[off..off + size]);
        off += size;
        match dec.send_packet(Some(&p)) {
            Ok(()) => match dec.receive_frame() {
                Ok(frame) => {
                    assert_eq!(frame.width, 640, "pkt {i}");
                    assert_eq!(frame.height, 480, "pkt {i}");
                    let mut raw = Vec::new();
                    let stride = frame.linesize[0] as usize;
                    let row = frame.width as usize * 2;
                    let plane = frame.plane(0);
                    for y in 0..frame.height as usize {
                        raw.extend_from_slice(&plane[y * stride..y * stride + row]);
                    }
                    frames.push(md5_hex(&raw));
                }
                Err(e) => last_err = Some((i, e)),
            },
            Err(e) => last_err = Some((i, e)),
        }
    }
    assert_eq!(frames, expected, "decoded frame MD5 list");
    let (err_pkt, err) = last_err.expect("truncated packet must error");
    assert_eq!(err_pkt, sizes.len() - 1);
    assert_eq!(err, rustmpeg_util::AVERROR_INVALIDDATA);
}

/// Arbitrary bytes and prefixes never panic.
#[test]
fn sanm_never_panics_on_garbage() {
    let mut dec = SanmDecoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SANM);
    par.width = 64;
    par.height = 48;
    dec.open(&par).unwrap();
    for seed in 0..24u64 {
        let raw = lcg_bytes(seed, (seed as usize * 37) % 5000);
        let p = AVPacket::new(&raw);
        let _ = dec.send_packet(Some(&p));
        let _ = dec.receive_frame();
    }
    // Version 0 path (extradata present) with garbage.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SANM);
    par.width = 64;
    par.height = 48;
    par.extradata = vec![0u8; 1026];
    let mut dec = SanmDecoder::new();
    dec.open(&par).unwrap();
    for seed in 0..8u64 {
        let raw = lcg_bytes(seed + 100, (seed as usize * 53) % 3000);
        let p = AVPacket::new(&raw);
        let _ = dec.send_packet(Some(&p));
        let _ = dec.receive_frame();
    }
}
