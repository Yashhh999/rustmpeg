//! Oracle batch 18: self-contained `libavcodec` video codecs.
//!
//! Every fixture under `tests/<codec>_enc/` was produced with system ffmpeg
//! 9.1: the raw input frames are fed to the C encoder with `-f rawvideo`,
//! the expected packet stream is the encoder's raw output (`-f rawvideo`),
//! and the reference decode is `ffmpeg`'s decoder output for the same
//! stream. The `cmd` line inside `meta.txt` records the exact command.
//!
//! Checks per fixture:
//! * every encoded packet is byte-identical to FFmpeg's (concatenated
//!   payload and per-packet sizes);
//! * decoding our packets with the Rust decoder reproduces FFmpeg's decoded
//!   frames plane-for-plane (PIXEL-EXACT, every frame).
//!
//! No ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn meta(dir: &str, name: &str) -> std::collections::HashMap<String, String> {
    let txt = String::from_utf8(asset(dir, &format!("{name}_meta.txt"))).unwrap();
    txt.lines()
        .filter_map(|l| l.split_once(' ').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect()
}

/// Splits a raw planar input blob into one `AVFrame` per frame.
/// `planes` lists `(plane_index, width, height, bytes_per_sample)`.
fn split_frames(
    blob: &[u8],
    width: i32,
    height: i32,
    format: i32,
    planes: &[(usize, usize, usize, usize)],
) -> Vec<AVFrame> {
    let frame_bytes: usize = planes.iter().map(|&(_, w, h, bps)| w * h * bps).sum();
    assert!(frame_bytes > 0 && blob.len() % frame_bytes == 0, "input size");
    let mut out = Vec::new();
    for (n, chunk) in blob.chunks_exact(frame_bytes).enumerate() {
        let mut f = AVFrame::new();
        f.width = width;
        f.height = height;
        f.format = format;
        f.pts = n as i64;
        let mut off = 0;
        for &(p, w, h, bps) in planes {
            let len = w * h * bps;
            f.buf[p] = Some(AVBuffer::from_bytes(&chunk[off..off + len]));
            f.linesize[p] = (w * bps) as i32;
            off += len;
        }
        out.push(f);
    }
    out
}

/// Packs the visible part of every plane like `-f rawvideo` does.
fn pack_frame(f: &AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p].max(0) as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = y * ls;
            let end = (row + w).min(plane.len());
            let start = row.min(end);
            out.extend_from_slice(&plane[start..end]);
            out.resize(out.len() + (row + w).saturating_sub(end), 0);
        }
    }
    out
}

// ------------------------------------------------------------------- cfhd

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CFHD;
use rustmpeg_codecs_video::cfhd::CfhdDecoder;
use rustmpeg_codecs_video::cfhd_enc::CfhdEncoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE;

/// `AV_PIX_FMT_GBRP12LE` (libavutil/pixfmt.h value).
const GBRP12LE: i32 = 135;
/// `AV_PIX_FMT_GBRAP12LE` (libavutil/pixfmt.h value).
const GBRAP12LE: i32 = 161;

struct CfhdFixture {
    name: &'static str,
    w: i32,
    h: i32,
    pix: i32,
    quality: i32,
    /// Input planes as `(plane, width_samples, height, bytes_per_sample)`.
    in_planes: &'static [(usize, usize, usize, usize)],
    /// Packed output planes as `(plane, width_bytes, height)`.
    pack: &'static [(usize, usize, usize)],
}

fn cfhd_case(fx: &CfhdFixture) {
    let dir = "cfhd_enc";
    let m = meta(dir, fx.name);
    assert!(m["cmd"].contains("cfhd"));
    let input = asset(dir, &format!("{}_in.yuv", fx.name));
    let oracle = asset(dir, &format!("{}_oracle.raw", fx.name));
    let reference = asset(dir, &format!("{}_ref.yuv", fx.name));

    let frames = split_frames(&input, fx.w, fx.h, fx.pix, fx.in_planes);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CFHD);
    par.width = fx.w;
    par.height = fx.h;
    par.format = fx.pix;

    let mut enc = CfhdEncoder::new().with_quality(fx.quality);
    enc.open(&par).unwrap();
    let mut packets = Vec::new();
    for f in &frames {
        enc.send_frame(Some(f)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_util::AVERROR_EOF);

    assert_eq!(packets.len(), frames.len(), "{}: packet count", fx.name);
    let sizes: Vec<usize> = m["pkt_sizes"]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(sizes.len(), packets.len(), "{}: pkt_sizes count", fx.name);
    let mut off = 0usize;
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.len(), sizes[i], "{}: packet {i} size", fx.name);
        assert_eq!(
            p.as_slice(),
            &oracle[off..off + sizes[i]],
            "{}: packet {i} payload",
            fx.name
        );
        off += sizes[i];
    }
    assert_eq!(off, oracle.len(), "{}: oracle stream size", fx.name);

    // Pixel-exact: decode our packets and compare with ffmpeg's decode.
    let mut dec = CfhdDecoder::new();
    dec.open(&par).unwrap();
    let mut decoded = Vec::new();
    for p in &packets {
        dec.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            decoded.push(pack_frame(&f, fx.pack));
        }
    }
    let frame_size: usize = fx.pack.iter().map(|&(_, w, h)| w * h).sum();
    let ref_frames: Vec<&[u8]> = reference.chunks(frame_size).collect();
    assert_eq!(decoded.len(), ref_frames.len(), "{}: decoded frames", fx.name);
    for (i, (got, want)) in decoded.iter().zip(&ref_frames).enumerate() {
        assert_eq!(got.as_slice(), *want, "{}: decoded frame {i}", fx.name);
    }
}

#[test]
fn cfhd_encoder_matches_oracle() {
    cfhd_case(&CfhdFixture {
        name: "yuv422p10_64x48",
        w: 64,
        h: 48,
        pix: AV_PIX_FMT_YUV422P10LE,
        quality: 0,
        in_planes: &[(0, 64, 48, 2), (1, 32, 48, 2), (2, 32, 48, 2)],
        pack: &[(0, 128, 48), (1, 64, 48), (2, 64, 48)],
    });
    cfhd_case(&CfhdFixture {
        name: "gbrp12_64x32",
        w: 64,
        h: 32,
        pix: GBRP12LE,
        quality: 8,
        in_planes: &[(0, 64, 32, 2), (1, 64, 32, 2), (2, 64, 32, 2)],
        pack: &[(0, 128, 32), (1, 128, 32), (2, 128, 32)],
    });
    cfhd_case(&CfhdFixture {
        name: "gbrap12_48x40",
        w: 48,
        h: 40,
        pix: GBRAP12LE,
        quality: 0,
        in_planes: &[(0, 48, 40, 2), (1, 48, 40, 2), (2, 48, 40, 2), (3, 48, 40, 2)],
        pack: &[(0, 96, 40), (1, 96, 40), (2, 96, 40), (3, 96, 40)],
    });
}

#[test]
fn cfhd_encoder_truncated_never_panics() {
    // Feed frames whose planes are shorter than their linesize claims and
    // odd parameter sets; the encoder must return errors, never panic.
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CFHD);
    par.width = 16;
    par.height = 32;
    par.format = AV_PIX_FMT_YUV422P10LE;
    let mut enc = CfhdEncoder::new();
    enc.open(&par).unwrap();

    let mut f = AVFrame::new();
    f.width = 16;
    f.height = 32;
    f.format = AV_PIX_FMT_YUV422P10LE;
    for p in 0..3 {
        f.linesize[p] = if p == 0 { 32 } else { 16 };
        f.buf[p] = Some(AVBuffer::from_bytes(&[0u8; 7]));
    }
    let _ = enc.send_frame(Some(&f));
    let _ = enc.receive_packet();

    // Bad configuration is rejected.
    let mut bad = AVCodecParameters::new(0, AV_CODEC_ID_CFHD);
    bad.width = 17;
    bad.height = 32;
    bad.format = AV_PIX_FMT_YUV422P10LE;
    assert!(CfhdEncoder::new().open(&bad).is_err());
    bad.width = 16;
    bad.height = 8;
    assert!(CfhdEncoder::new().open(&bad).is_err());
}

// -------------------------------------------------------------------- roq

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ROQ;
use rustmpeg_codecs_video::roq::RoqDecoder;
use rustmpeg_codecs_video::roq_video_enc::RoqVideoEncoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P;

struct RoqFixture {
    name: &'static str,
    w: i32,
    h: i32,
    frames: usize,
}

fn roq_case(fx: &RoqFixture) {
    let dir = "roq_enc";
    let m = meta(dir, fx.name);
    assert!(m["cmd"].contains("roqvideo"));
    let input = asset(dir, &format!("{}_in.yuv", fx.name));
    let oracle = asset(dir, &format!("{}_oracle.raw", fx.name));
    let reference = asset(dir, &format!("{}_ref.yuv", fx.name));

    let planes = [
        (0usize, fx.w as usize, fx.h as usize, 1usize),
        (1, fx.w as usize, fx.h as usize, 1),
        (2, fx.w as usize, fx.h as usize, 1),
    ];
    let frames = split_frames(&input, fx.w, fx.h, AV_PIX_FMT_YUVJ444P, &planes);
    assert_eq!(frames.len(), fx.frames);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ROQ);
    par.width = fx.w;
    par.height = fx.h;
    par.format = AV_PIX_FMT_YUVJ444P;

    let mut enc = RoqVideoEncoder::new();
    enc.open(&par).unwrap();
    let mut packets = Vec::new();
    for f in &frames {
        enc.send_frame(Some(f)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_util::AVERROR_EOF);

    let sizes: Vec<usize> = m["pkt_sizes"]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(sizes.len(), packets.len(), "{}: packet count", fx.name);
    let mut off = 0usize;
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.len(), sizes[i], "{}: packet {i} size", fx.name);
        assert_eq!(
            p.as_slice(),
            &oracle[off..off + sizes[i]],
            "{}: packet {i} payload",
            fx.name
        );
        off += sizes[i];
    }
    assert_eq!(off, oracle.len(), "{}: oracle stream size", fx.name);

    let mut dec = RoqDecoder::new();
    dec.open(&par).unwrap();
    let mut decoded = Vec::new();
    for p in &packets {
        dec.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            decoded.push(pack_frame(
                &f,
                &[
                    (0, fx.w as usize, fx.h as usize),
                    (1, fx.w as usize, fx.h as usize),
                    (2, fx.w as usize, fx.h as usize),
                ],
            ));
        }
    }
    let frame_size = (fx.w * fx.h * 3) as usize;
    let ref_frames: Vec<&[u8]> = reference.chunks(frame_size).collect();
    assert_eq!(decoded.len(), ref_frames.len(), "{}: decoded frames", fx.name);
    for (i, (got, want)) in decoded.iter().zip(&ref_frames).enumerate() {
        assert_eq!(got.as_slice(), *want, "{}: decoded frame {i}", fx.name);
    }
}

#[test]
fn roq_encoder_matches_oracle() {
    roq_case(&RoqFixture {
        name: "roq_64x64",
        w: 64,
        h: 64,
        frames: 3,
    });
    roq_case(&RoqFixture {
        name: "roq_32x32",
        w: 32,
        h: 32,
        frames: 2,
    });
}

#[test]
#[test]
fn roq_encoder_bad_params_never_panic() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ROQ);
    par.width = 17;
    par.height = 16;
    par.format = AV_PIX_FMT_YUVJ444P;
    assert!(RoqVideoEncoder::new().open(&par).is_err());
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_YUV422P10LE;
    assert!(RoqVideoEncoder::new().open(&par).is_err());

    // A short frame is accepted by the safe layer (reads are zero-filled).
    par.format = AV_PIX_FMT_YUVJ444P;
    let mut enc = RoqVideoEncoder::new();
    enc.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.width = 16;
    f.height = 16;
    f.format = AV_PIX_FMT_YUVJ444P;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 3]));
    let _ = enc.send_frame(Some(&f));
    let _ = enc.receive_packet();
}

// ---------------------------------------------------------------- cinepak

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CINEPAK;
use rustmpeg_codecs_video::cinepak::CinepakDecoder;
use rustmpeg_codecs_video::cinepak_enc::CinepakEncoder;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24};

struct CinepakFixture {
    name: &'static str,
    w: i32,
    h: i32,
    pix: i32,
    ext: &'static str,
    in_planes: &'static [(usize, usize, usize, usize)],
    pack: &'static [(usize, usize, usize)],
}

fn cinepak_case(fx: &CinepakFixture) {
    let dir = "cinepak_enc";
    let m = meta(dir, fx.name);
    assert!(m["cmd"].contains("cinepak"));
    let input = asset(dir, &format!("{}_in.{}", fx.name, fx.ext));
    let oracle = asset(dir, &format!("{}_oracle.raw", fx.name));
    let reference = asset(dir, &format!("{}_ref.{}", fx.name, fx.ext));

    let frames = split_frames(&input, fx.w, fx.h, fx.pix, fx.in_planes);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CINEPAK);
    par.width = fx.w;
    par.height = fx.h;
    par.format = fx.pix;

    let mut enc = CinepakEncoder::new();
    enc.open(&par).unwrap();
    let mut packets = Vec::new();
    for f in &frames {
        enc.send_frame(Some(f)).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_util::AVERROR_EOF);

    let sizes: Vec<usize> = m["pkt_sizes"]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(sizes.len(), packets.len(), "{}: packet count", fx.name);
    let mut off = 0usize;
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.len(), sizes[i], "{}: packet {i} size", fx.name);
        assert_eq!(
            p.as_slice(),
            &oracle[off..off + sizes[i]],
            "{}: packet {i} payload",
            fx.name
        );
        off += sizes[i];
    }
    assert_eq!(off, oracle.len(), "{}: oracle stream size", fx.name);

    let mut dec = CinepakDecoder::new();
    dec.open(&par).unwrap();
    let mut decoded = Vec::new();
    for p in &packets {
        dec.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            decoded.push(pack_frame(&f, fx.pack));
        }
    }
    let frame_size: usize = fx.pack.iter().map(|&(_, w, h)| w * h).sum();
    let ref_frames: Vec<&[u8]> = reference.chunks(frame_size).collect();
    assert_eq!(decoded.len(), ref_frames.len(), "{}: decoded frames", fx.name);
    for (i, (got, want)) in decoded.iter().zip(&ref_frames).enumerate() {
        assert_eq!(got.as_slice(), *want, "{}: decoded frame {i}", fx.name);
    }
}

#[test]
fn cinepak_encoder_matches_oracle() {
    cinepak_case(&CinepakFixture {
        name: "rgb24_32x24",
        w: 32,
        h: 24,
        pix: AV_PIX_FMT_RGB24,
        ext: "rgb",
        in_planes: &[(0, 32, 24, 3)],
        pack: &[(0, 96, 24)],
    });
    cinepak_case(&CinepakFixture {
        name: "gray8_32x24",
        w: 32,
        h: 24,
        pix: AV_PIX_FMT_GRAY8,
        ext: "rgb",
        in_planes: &[(0, 32, 24, 1)],
        pack: &[(0, 96, 24)],
    });
}


#[test]
fn roq_encoder_short_input_never_panics() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ROQ);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_YUVJ444P;
    let mut enc = RoqVideoEncoder::new();
    enc.open(&par).unwrap();
    for len in [0usize, 1, 5, 40] {
        let mut f = AVFrame::new();
        f.width = 16;
        f.height = 16;
        f.format = AV_PIX_FMT_YUVJ444P;
        for p in 0..3 {
            f.linesize[p] = 4096; // absurd stride
            f.buf[p] = Some(AVBuffer::from_bytes(&vec![0x5au8; len]));
        }
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }
    let _ = enc.send_frame(None);
    let _ = enc.receive_packet();
}

#[test]
fn cinepak_encoder_bad_params_never_panic() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CINEPAK);
    par.width = 6; // not a multiple of four
    par.height = 8;
    par.format = AV_PIX_FMT_GRAY8;
    assert!(CinepakEncoder::new().open(&par).is_err());

    par.width = 8;
    par.height = 8;
    par.format = AV_PIX_FMT_YUV422P10LE; // unsupported
    assert!(CinepakEncoder::new().open(&par).is_err());

    par.format = AV_PIX_FMT_GRAY8;
    let mut enc = CinepakEncoder::new();
    enc.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.width = 8;
    f.height = 8;
    f.format = AV_PIX_FMT_GRAY8;
    f.linesize[0] = 1000;
    f.buf[0] = Some(AVBuffer::from_bytes(&[7u8; 3]));
    let _ = enc.send_frame(Some(&f));
    let _ = enc.receive_packet();
}

// --------------------------------------------------------------------- ass

use rustmpeg_codecs_video::ass::{
    ass_add_rect, ass_add_rect2, ass_bprint_text_event, ass_decoder_flush, ass_get_dialog,
    ass_subtitle_header_default, AssSubtitle, AV_CODEC_FLAG2_RO_FLUSH_NOOP,
};

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

#[test]
fn ass_bprint_text_event_matches_c() {
    // Golden vectors generated by compiling the verbatim
    // ff_ass_bprint_text_event from upstream libavcodec/ass.c with gcc and
    // stubbing AVBPrint (av_bprintf/av_bprint_chars). Format:
    // name input-hex linebreaks keep output-hex
    let cases = [
        ("braces", "48656c6c6f207b776f726c647d205c4e206261636b736c6173680a", "", 0, "48656c6c6f205c7b7b7d776f726c647d205ce281a04e206261636b736c617368"),
        ("linebreaks", "617c627c63", "7c", 0, "615c4e625c4e63"),
        ("wordjoiner", "5ce281a078", "", 0, "5ce281a078"),
        ("wordjoiner_end", "5ce281a0", "", 0, "5ce281a0"),
        ("backslash_end", "5c", "", 0, "5ce281a0"),
        ("crlf", "610d0a62", "", 0, "615c4e62"),
        ("lone_cr", "610d62", "", 0, "610d62"),
        ("nl_mid_end", "610a620a", "", 0, "615c4e62"),
        ("nul", "61626300646566", "", 0, "616263"),
        ("highbytes", "ff8001", "", 0, "ff8001"),
        ("keep_markup", "7b787d205c790a", "", 1, "7b787d205c79"),
        ("brace_alone", "7b", "", 0, "5c7b7b7d"),
        ("brace_backslash", "5c7b", "", 0, "5ce281a05c7b7b7d"),
        ("crlf_only", "0d0a", "", 0, ""),
        ("empty", "", "", 0, ""),
    ];
    for (name, input, lb, keep, want) in cases {
        let lb = if lb.is_empty() { None } else { Some(unhex(lb)) };
        let got = ass_bprint_text_event(&unhex(input), lb.as_deref(), keep != 0);
        assert_eq!(got, unhex(want), "{name}");
    }
}

#[test]
fn ass_header_matches_oracle() {
    // Header written by ffmpeg 9.1 for `-f srt -i in.srt -c:s ass out.ass`
    // with and without `-fflags +bitexact -flags +bitexact`.
    let bitexact = String::from_utf8(asset("ass", "ass_out.ass")).unwrap();
    let hdr = ass_subtitle_header_default(true, "63.31.100");
    assert!(bitexact.starts_with(&hdr), "bitexact header prefix");

    let versioned = String::from_utf8(asset("ass", "ass_out_versioned.ass")).unwrap();
    // The system ffmpeg 9.1 reports libavcodec 63.24.100.
    let hdr = ass_subtitle_header_default(false, "63.24.100");
    assert!(versioned.starts_with(&hdr), "versioned header prefix");

    // The dialogue lines follow the events format line.
    assert_eq!(
        bitexact
            .lines()
            .filter(|l| l.starts_with("Dialogue:"))
            .count(),
        3
    );
}

#[test]
fn ass_dialog_and_rect_growth() {
    assert_eq!(
        ass_get_dialog(4, 1, None, None, "hello"),
        "4,1,Default,,0,0,0,,hello"
    );
    assert_eq!(
        ass_get_dialog(0, 0, Some("Style"), Some("Speaker"), "x"),
        "0,0,Style,Speaker,0,0,0,,x"
    );

    // ff_ass_add_rect2 growth: nb = num + num/16 + 1 when nb <= num.
    let mut sub = AssSubtitle::new();
    let mut nb = 0u32;
    let mut expected = 0u64;
    for i in 0..40usize {
        ass_add_rect2(&mut sub, &format!("d{i}"), i as i32, 0, None, None, Some(&mut nb)).unwrap();
        if expected <= i as u64 {
            expected = i as u64 + (i as u64) / 16 + 1;
        }
        assert_eq!(u64::from(nb), expected, "capacity after {i}");
        assert_eq!(sub.num_rects, i + 1);
        assert_eq!(sub.rects[i].as_ref().unwrap().ass.as_deref(), Some(ass_get_dialog(i as i32, 0, None, None, &format!("d{i}")).as_str()));
    }

    // No capacity pointer: one slot per rect.
    let mut sub = AssSubtitle::new();
    ass_add_rect(&mut sub, "a", 0, 0, None, None).unwrap();
    ass_add_rect(&mut sub, "b", 1, 0, None, None).unwrap();
    assert_eq!(sub.rects.len(), 2);
    assert_eq!(sub.num_rects, 2);

    let mut ro = 7;
    ass_decoder_flush(&mut ro, 0);
    assert_eq!(ro, 0);
    let mut ro = 7;
    ass_decoder_flush(&mut ro, AV_CODEC_FLAG2_RO_FLUSH_NOOP);
    assert_eq!(ro, 7);
}


