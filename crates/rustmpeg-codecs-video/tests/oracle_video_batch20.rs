//! Oracle batch 20: literal ports of `libavcodec` video codec entries from
//! FFmpeg release/9.1:
//! - `svq1enc.c` (SVQ1 I-frame encoder)
//! - `dvenc.c` (DV encoder)
//! - `speedhqenc.c` (SpeedHQ encoder)
//! - `null.c` (vnull video encoder/decoder)
//!
//! Fixtures under `tests/<codec>/` were generated with system ffmpeg 9.1
//! (`-cpuflags 0`), and the tests never invoke ffmpeg. For each encoder the
//! produced packets are compared byte-for-byte against the oracle encoder,
//! and the packets are decoded with both the ported decoder and compared
//! pixel-exact against ffmpeg's decoded raw frames.

use std::path::Path;

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn asset_text(dir: &str, name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn unhex(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert!(s.len() % 2 == 0, "odd hex string");
    s.as_bytes()
        .chunks_exact(2)
        .map(|p| {
            let hi = (p[0] as char).to_digit(16).unwrap();
            let lo = (p[1] as char).to_digit(16).unwrap();
            ((hi << 4) | lo) as u8
        })
        .collect()
}

fn packets_from_hex(dir: &str) -> Vec<Vec<u8>> {
    asset_text(dir, "pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(unhex)
        .collect()
}

fn pack_frame(f: &rustmpeg_util::AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = y * ls;
            out.extend_from_slice(&plane[row..row + w]);
        }
    }
    out
}

// ------------------------------------------------------------------ SVQ1

#[test]
fn svq1_encoder_packets_and_decoded_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ1;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
    use rustmpeg_codecs_video::{Svq1Decoder, Svq1Encoder};
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV410P;
    use rustmpeg_util::AVPacket;

    fn run_case(name: &str, w: usize, h: usize, qscale: usize) {
        let dir = format!("svq1enc/{name}");
        let input = asset(&dir, "in.yuv");
        let ref_yuv = asset(&dir, "ref.yuv");
        let expected_pkts = packets_from_hex(&dir);
        let cw = w / 4;
        let ch = h / 4;
        let frame_size = w * h + 2 * cw * ch;
        assert_eq!(input.len() % frame_size, 0);
        assert_eq!(ref_yuv.len(), input.len());
        let nframes = input.len() / frame_size;

        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
        par.width = w as i32;
        par.height = h as i32;
        par.format = AV_PIX_FMT_YUV410P;
        let mut enc = Svq1Encoder::new();
        enc.open(&par).expect("open svq1 encoder");
        assert_eq!(enc.codec_id(), AV_CODEC_ID_SVQ1);
        assert_eq!(enc.name(), "svq1");

        let mut got_pkts = Vec::new();
        for i in 0..nframes {
            let raw = &input[i * frame_size..(i + 1) * frame_size];
            let mut f = rustmpeg_util::AVFrame::new();
            f.width = w as i32;
            f.height = h as i32;
            f.format = AV_PIX_FMT_YUV410P;
            f.quality = 118 * qscale as i32; // FF_QP2LAMBDA * qscale
            f.pts = i as i64;
            let y = &raw[..w * h];
            let u = &raw[w * h..w * h + cw * ch];
            let v = &raw[w * h + cw * ch..];
            f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(y));
            f.linesize[0] = w as i32;
            f.buf[1] = Some(rustmpeg_util::AVBuffer::from_bytes(u));
            f.linesize[1] = cw as i32;
            f.buf[2] = Some(rustmpeg_util::AVBuffer::from_bytes(v));
            f.linesize[2] = cw as i32;
            enc.send_frame(Some(&f)).expect("send frame");
            while let Ok(pkt) = enc.receive_packet() {
                got_pkts.push(pkt.data().to_vec());
            }
        }
        enc.send_frame(None).expect("flush");
        assert!(enc.receive_packet().is_err());

        assert_eq!(got_pkts.len(), expected_pkts.len(), "{name}: packet count");
        for (i, (got, want)) in got_pkts.iter().zip(&expected_pkts).enumerate() {
            assert_eq!(got.len(), want.len(), "{name}: packet {i} size");
            assert_eq!(got, want, "{name}: packet {i} bytes");
        }

        // Decode with the ported SVQ1 decoder and compare to ffmpeg's raw output.
        let mut dpar = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
        dpar.width = w as i32;
        dpar.height = h as i32;
        let mut dec = Svq1Decoder::new();
        dec.open(&dpar).expect("open svq1 decoder");
        let planes = [(0usize, w, h), (1, cw, ch), (2, cw, ch)];
        let mut frames = Vec::new();
        for pkt in &expected_pkts {
            dec.send_packet(Some(&AVPacket::new(pkt))).expect("send packet");
            while let Ok(f) = dec.receive_frame() {
                frames.push(pack_frame(&f, &planes));
            }
        }
        assert_eq!(frames.len(), nframes, "{name}: decoded frame count");
        for (i, frame) in frames.iter().enumerate() {
            let want = &ref_yuv[i * frame_size..(i + 1) * frame_size];
            assert_eq!(frame.as_slice(), want, "{name}: frame {i} pixel-exact");
        }
    }

    run_case("32x24_q5", 32, 24, 5);
    run_case("32x24_q1", 32, 24, 1);
    run_case("160x120_q3", 160, 120, 3);
}

// -------------------------------------------------------------------- DV
//
// `tests/dvenc/<case>/`:
// - `in.yuv.z`: zlib-compressed raw input frames (profile pixel format)
// - `pkt.bin.z`: zlib-compressed DV packets, one `frame_size` chunk per frame
//   as emitted by `ffmpeg -c:v dvvideo -threads 1 -cpuflags 0`
// - `ref.yuv.z`: zlib-compressed raw frames decoded by ffmpeg 9.1
// - `meta.txt`: geometry/time_base

fn inflate_asset(dir: &str, name: &str) -> Vec<u8> {
    let raw = asset(dir, name);
    rustmpeg_bitstream::inflate::inflate_zlib(&raw)
        .unwrap_or_else(|_| panic!("inflate {dir}/{name}"))
}

fn dv_case(name: &str, w: usize, h: usize, pix_fmt: i32, time_base: (i32, i32), planar: &[(usize, usize)]) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
    use rustmpeg_codecs_video::{DvDecoder, DvEncoder};
    use rustmpeg_util::{AVRational, AVPacket};

    let dir = format!("dvenc/{name}");
    let input = inflate_asset(&dir, "in.yuv.z");
    let pkt_all = inflate_asset(&dir, "pkt.bin.z");
    let ref_yuv = inflate_asset(&dir, "ref.yuv.z");
    let frame_size: usize = planar.iter().map(|&(pw, ph)| pw * ph).sum();
    assert_eq!(input.len() % frame_size, 0);
    assert_eq!(ref_yuv.len(), input.len());
    let nframes = input.len() / frame_size;
    assert_eq!(pkt_all.len() % nframes, 0);
    let pkt_size = pkt_all.len() / nframes;

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    par.width = w as i32;
    par.height = h as i32;
    par.format = pix_fmt;
    let mut enc = DvEncoder::new();
    enc.time_base = AVRational::new(time_base.0, time_base.1);
    enc.open(&par).expect("open dv encoder");
    assert_eq!(enc.codec_id(), AV_CODEC_ID_DVVIDEO);
    assert_eq!(enc.name(), "dvvideo");

    let mut got_pkts = Vec::new();
    for i in 0..nframes {
        let raw = &input[i * frame_size..(i + 1) * frame_size];
        let mut f = rustmpeg_util::AVFrame::new();
        f.width = w as i32;
        f.height = h as i32;
        f.format = pix_fmt;
        f.pts = i as i64;
        let mut off = 0usize;
        for (plane, &(pw, ph)) in planar.iter().enumerate() {
            let data = &raw[off..off + pw * ph];
            off += pw * ph;
            f.buf[plane] = Some(rustmpeg_util::AVBuffer::from_bytes(data));
            f.linesize[plane] = pw as i32;
        }
        enc.send_frame(Some(&f)).expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            got_pkts.push(pkt.data().to_vec());
        }
    }
    enc.send_frame(None).expect("flush");
    assert!(enc.receive_packet().is_err());

    assert_eq!(got_pkts.len(), nframes, "{name}: packet count");
    for (i, got) in got_pkts.iter().enumerate() {
        let want = &pkt_all[i * pkt_size..(i + 1) * pkt_size];
        assert_eq!(got.len(), pkt_size, "{name}: packet {i} size");
        if got.as_slice() != want {
            let pos = (0..pkt_size).find(|&k| got[k] != want[k]).unwrap();
            panic!(
                "{name}: packet {i} differs at offset {pos}: got {:02x?} want {:02x?}",
                &got[pos..(pos + 16).min(pkt_size)],
                &want[pos..(pos + 16).min(pkt_size)]
            );
        }
    }

    // Decode with the ported DV decoder and compare to ffmpeg's raw output.
    let mut dpar = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    dpar.width = w as i32;
    dpar.height = h as i32;
    let mut dec = DvDecoder::new();
    dec.open(&dpar).expect("open dv decoder");
    let planes: Vec<(usize, usize, usize)> =
        planar.iter().enumerate().map(|(p, &(pw, ph))| (p, pw, ph)).collect();
    let mut frames = Vec::new();
    for pkt in got_pkts.chunks(1) {
        dec.send_packet(Some(&AVPacket::new(&pkt[0]))).expect("send packet");
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    assert_eq!(frames.len(), nframes, "{name}: decoded frame count");
    for (i, frame) in frames.iter().enumerate() {
        let want = &ref_yuv[i * frame_size..(i + 1) * frame_size];
        assert_eq!(frame.as_slice(), want, "{name}: frame {i} pixel-exact");
    }
}

#[test]
fn dv_encoder_ntsc411_packets_and_decoded_frames_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P;
    dv_case(
        "ntsc411",
        720,
        480,
        AV_PIX_FMT_YUV411P,
        (1001, 30000),
        &[(720, 480), (180, 480), (180, 480)],
    );
}

#[test]
fn dv_encoder_pal420_packets_and_decoded_frames_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    dv_case(
        "pal420",
        720,
        576,
        AV_PIX_FMT_YUV420P,
        (1, 25),
        &[(720, 576), (360, 288), (360, 288)],
    );
}

#[test]
fn dv_encoder_ntsc422_packets_and_decoded_frames_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
    dv_case(
        "ntsc422",
        720,
        480,
        AV_PIX_FMT_YUV422P,
        (1001, 30000),
        &[(720, 480), (360, 480), (360, 480)],
    );
}

// ---------------------------------------------------------------- SpeedHQ
//
// `tests/speedhqenc/<case>/`:
// - `in.yuv.z`, `ref.yuv.z`: zlib-compressed raw input / ffmpeg-decoded frames
// - `pkt.bin.z`: zlib-compressed packets
// - `sizes.txt`: packet sizes, one per line
// - `meta.txt`: width, height, pix_fmt, qscale, frames

fn speedhq_case(
    name: &str,
    w: usize,
    h: usize,
    pix_fmt: i32,
    codec_tag: u32,
    qscale: i32,
    planar: &[(usize, usize)],
) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SPEEDHQ;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
    use rustmpeg_codecs_video::{SpeedHqDecoder, SpeedHqEncoder};
    use rustmpeg_util::AVPacket;

    let dir = format!("speedhqenc/{name}");
    let input = inflate_asset(&dir, "in.yuv.z");
    let pkt_all = inflate_asset(&dir, "pkt.bin.z");
    let ref_yuv = inflate_asset(&dir, "ref.yuv.z");
    let sizes: Vec<usize> = asset_text(&dir, "sizes.txt")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect();
    let frame_size: usize = planar.iter().map(|&(pw, ph)| pw * ph).sum();
    assert_eq!(input.len() % frame_size, 0);
    let nframes = input.len() / frame_size;
    assert_eq!(sizes.len(), nframes);
    assert_eq!(pkt_all.len(), sizes.iter().sum::<usize>());

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SPEEDHQ);
    par.width = w as i32;
    par.height = h as i32;
    par.format = pix_fmt;
    let mut enc = SpeedHqEncoder::with_qscale(qscale);
    enc.open(&par).expect("open speedhq encoder");
    assert_eq!(enc.codec_id(), AV_CODEC_ID_SPEEDHQ);
    assert_eq!(enc.name(), "speedhq");

    let mut got_pkts = Vec::new();
    for i in 0..nframes {
        let raw = &input[i * frame_size..(i + 1) * frame_size];
        let mut f = rustmpeg_util::AVFrame::new();
        f.width = w as i32;
        f.height = h as i32;
        f.format = pix_fmt;
        f.quality = 118 * qscale;
        f.pts = i as i64;
        let mut off = 0usize;
        for (plane, &(pw, ph)) in planar.iter().enumerate() {
            let data = &raw[off..off + pw * ph];
            off += pw * ph;
            f.buf[plane] = Some(rustmpeg_util::AVBuffer::from_bytes(data));
            f.linesize[plane] = pw as i32;
        }
        enc.send_frame(Some(&f)).expect("send frame");
        while let Ok(pkt) = enc.receive_packet() {
            got_pkts.push(pkt.data().to_vec());
        }
    }
    enc.send_frame(None).expect("flush");
    assert!(enc.receive_packet().is_err());

    assert_eq!(got_pkts.len(), nframes, "{name}: packet count");
    let mut pos = 0usize;
    for (i, got) in got_pkts.iter().enumerate() {
        let want = &pkt_all[pos..pos + sizes[i]];
        pos += sizes[i];
        assert_eq!(got.len(), sizes[i], "{name}: packet {i} size");
        if got.as_slice() != want {
            let off = (0..sizes[i]).find(|&k| got[k] != want[k]).unwrap();
            panic!(
                "{name}: packet {i} differs at offset {off}: got {:02x?} want {:02x?}",
                &got[off..(off + 16).min(sizes[i])],
                &want[off..(off + 16).min(sizes[i])]
            );
        }
    }

    // Decode the produced packets with the ported SpeedHQ decoder and compare
    // to ffmpeg's raw output.
    let mut dpar = AVCodecParameters::new(0, AV_CODEC_ID_SPEEDHQ);
    dpar.width = w as i32;
    dpar.height = h as i32;
    dpar.codec_tag = codec_tag;
    let mut dec = SpeedHqDecoder::new();
    dec.open(&dpar).expect("open speedhq decoder");
    let planes: Vec<(usize, usize, usize)> =
        planar.iter().enumerate().map(|(p, &(pw, ph))| (p, pw, ph)).collect();
    let mut frames = Vec::new();
    for pkt in &got_pkts {
        dec.send_packet(Some(&AVPacket::new(pkt))).expect("send packet");
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    assert_eq!(frames.len(), nframes, "{name}: decoded frame count");
    for (i, frame) in frames.iter().enumerate() {
        let want = &ref_yuv[i * frame_size..(i + 1) * frame_size];
        assert_eq!(frame.as_slice(), want, "{name}: frame {i} pixel-exact");
    }
}

#[test]
fn speedhq_encoder_yuv420_q2_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    speedhq_case(
        "yuv420_64x48_q2",
        64,
        48,
        AV_PIX_FMT_YUV420P,
        0x30514853,
        2,
        &[(64, 48), (32, 24), (32, 24)],
    );
}

#[test]
fn speedhq_encoder_yuv420_q10_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    speedhq_case(
        "yuv420_64x48_q10",
        64,
        48,
        AV_PIX_FMT_YUV420P,
        0x30514853,
        10,
        &[(64, 48), (32, 24), (32, 24)],
    );
}

#[test]
fn speedhq_encoder_yuv422_q5_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
    speedhq_case(
        "yuv422_64x64_q5",
        64,
        64,
        AV_PIX_FMT_YUV422P,
        0x32514853,
        5,
        &[(64, 64), (32, 64), (32, 64)],
    );
}

#[test]
fn speedhq_encoder_yuv444_q3_exact() {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P;
    speedhq_case(
        "yuv444_48x64_q3",
        48,
        64,
        AV_PIX_FMT_YUV444P,
        0x34514853,
        3,
        &[(48, 64), (48, 64), (48, 64)],
    );
}

// ------------------------------------------------------------------ vnull
//
// `tests/null/in.yuv` is a 16x16 YUV420P frame; `oracle.txt` records the
// ffmpeg 9.1 vnull behaviour (encoder emits 0 packets / 0 bytes, decoder
// emits 0 frames and exits 0).

#[test]
fn null_codec_matches_ffmpeg_behavior() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VNULL;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
    use rustmpeg_codecs_video::null::{null_decode, null_encode};
    use rustmpeg_codecs_video::{NullDecoder, NullEncoder};
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    use rustmpeg_util::{AVERROR_EOF, AVPacket};

    let raw = asset("null", "in.yuv");
    assert_eq!(raw.len(), 16 * 16 + 2 * 8 * 8);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VNULL);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_YUV420P;

    // Decoder: consumes packets, never produces a frame.
    let mut dec = NullDecoder::new();
    dec.open(&par).unwrap();
    assert_eq!(dec.codec_id(), AV_CODEC_ID_VNULL);
    assert_eq!(dec.name(), "vnull");
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);
    let pkt = AVPacket::new(&raw);
    assert_eq!(null_decode(&pkt), (raw.len() as i32, false));
    dec.send_packet(Some(&pkt)).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    // After flush reset, still no frames.
    dec.flush();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);

    // Encoder: consumes frames, never produces a packet.
    let mut enc = NullEncoder::new();
    enc.open(&par).unwrap();
    assert_eq!(enc.codec_id(), AV_CODEC_ID_VNULL);
    assert_eq!(enc.name(), "vnull");
    assert_eq!(null_encode(), (0, false));
    let mut frame = rustmpeg_util::AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    frame.format = AV_PIX_FMT_YUV420P;
    frame.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&raw[..256]));
    frame.linesize[0] = 16;
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    enc.flush();
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);
}

// -------------------------------------------------- malformed input safety

#[test]
fn encoders_reject_truncated_frames_without_panicking() {
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_SPEEDHQ, AV_CODEC_ID_SVQ1};
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::Encoder as _;
    use rustmpeg_codecs_video::{DvEncoder, SpeedHqEncoder, Svq1Encoder};
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV420P};
    use rustmpeg_util::{AVRational, AVFrame};

    fn empty_frame(pix: i32, w: i32, h: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = pix;
        f
    }

    // SVQ1: every truncated plane length must be rejected cleanly.
    let mut spar = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
    spar.width = 32;
    spar.height = 24;
    spar.format = AV_PIX_FMT_YUV410P;
    let mut svq1 = Svq1Encoder::new();
    svq1.open(&spar).unwrap();
    for len in [0usize, 1, 10, 32, 100, 700] {
        let mut f = empty_frame(AV_PIX_FMT_YUV410P, 32, 24);
        f.quality = 118 * 5;
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&vec![0u8; len]));
        f.linesize[0] = 32;
        f.linesize[1] = 8;
        f.linesize[2] = 8;
        assert!(svq1.send_frame(Some(&f)).is_err(), "svq1 len {len}");
    }
    // Wrong pix_fmt and unsupported gop_size.
    let mut badpar = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
    badpar.width = 32;
    badpar.height = 24;
    badpar.format = AV_PIX_FMT_YUV420P;
    let mut svq1_bad = Svq1Encoder::new();
    assert!(svq1_bad.open(&badpar).is_err());
    let mut svq1_p = Svq1Encoder::with_gop_size(12);
    assert!(svq1_p.open(&spar).is_err());

    // DV: truncated planes / wrong format / invalid profile.
    let mut dpar = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    dpar.width = 720;
    dpar.height = 480;
    dpar.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P;
    let mut dv = DvEncoder::new();
    dv.time_base = AVRational::new(1001, 30000);
    dv.open(&dpar).unwrap();
    for len in [0usize, 1, 100, 1000, 720 * 480] {
        let mut f = empty_frame(rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P, 720, 480);
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&vec![0u8; len]));
        f.linesize[0] = 720;
        f.linesize[1] = 180;
        f.linesize[2] = 180;
        assert!(dv.send_frame(Some(&f)).is_err(), "dv len {len}");
    }
    let mut dvbad = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    dvbad.width = 64;
    dvbad.height = 48;
    dvbad.format = AV_PIX_FMT_YUV420P;
    assert!(DvEncoder::new().open(&dvbad).is_err());

    // SpeedHQ: width not multiple of 16 -> PATCHWELCOME; truncated planes fail.
    let mut shpar = AVCodecParameters::new(0, AV_CODEC_ID_SPEEDHQ);
    shpar.width = 32;
    shpar.height = 32;
    shpar.format = AV_PIX_FMT_YUV420P;
    let mut shq = SpeedHqEncoder::with_qscale(2);
    shq.open(&shpar).unwrap();
    for len in [0usize, 1, 31, 32, 100] {
        let mut f = empty_frame(AV_PIX_FMT_YUV420P, 32, 32);
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&vec![0u8; len]));
        f.linesize[0] = 32;
        f.linesize[1] = 16;
        f.linesize[2] = 16;
        assert!(shq.send_frame(Some(&f)).is_err(), "speedhq len {len}");
    }
    let mut shbad = AVCodecParameters::new(0, AV_CODEC_ID_SPEEDHQ);
    shbad.width = 24;
    shbad.height = 32;
    shbad.format = AV_PIX_FMT_YUV420P;
    assert_eq!(SpeedHqEncoder::new().open(&shbad).unwrap_err(), rustmpeg_util::AVERROR_PATCHWELCOME);
}

#[test]
fn decoders_never_panic_on_truncated_packets() {
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_SPEEDHQ, AV_CODEC_ID_SVQ1};
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::Decoder as _;
    use rustmpeg_codecs_video::{DvDecoder, SpeedHqDecoder, Svq1Decoder};
    use rustmpeg_util::AVPacket;

    // SpeedHQ packet
    let shq_all = inflate_asset("speedhqenc/yuv420_64x48_q2", "pkt.bin.z");
    let shq_sizes: Vec<usize> = asset_text("speedhqenc/yuv420_64x48_q2", "sizes.txt")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect();
    let shq_pkt = &shq_all[..shq_sizes[0]];
    let mut shq_cuts: Vec<usize> = (0..32).collect();
    shq_cuts.extend([64, 80, 100, 200, shq_pkt.len() / 2, shq_pkt.len() - 1, shq_pkt.len()]);
    for cut in shq_cuts {
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SPEEDHQ);
        par.width = 64;
        par.height = 48;
        par.codec_tag = 0x30514853;
        let mut dec = SpeedHqDecoder::new();
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&shq_pkt[..cut])));
        let _ = dec.receive_frame();
    }
    for bad in [&b""[..], &b"\x00"[..], &[0xff; 64][..]] {
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SPEEDHQ);
        par.width = 64;
        par.height = 48;
        par.codec_tag = 0x30514853;
        let mut dec = SpeedHqDecoder::new();
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(bad)));
        let _ = dec.receive_frame();
    }

    // SVQ1 packet
    let svq_pkts = packets_from_hex("svq1enc/32x24_q5");
    let svq_pkt = &svq_pkts[0];
    for cut in [0usize, 1, 2, 3, 7, 8, 15, 32, svq_pkt.len() / 2, svq_pkt.len() - 1, svq_pkt.len()] {
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
        par.width = 32;
        par.height = 24;
        let mut dec = Svq1Decoder::new();
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&svq_pkt[..cut])));
        let _ = dec.receive_frame();
    }

    // DV packet (NTSC 411, 120000 bytes)
    let dv_all = inflate_asset("dvenc/ntsc411", "pkt.bin.z");
    let dv_pkt = &dv_all[..120000];
    for cut in [0usize, 1, 2, 3, 79, 80, 81, 559, 560, 563, 564, 1000, 60000, 119999, 120000] {
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
        par.width = 720;
        par.height = 480;
        let mut dec = DvDecoder::new();
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&dv_pkt[..cut])));
        let _ = dec.receive_frame();
    }
}
